from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


RELATIONS = ("surface", "drainage", "river", "adjacency")
# Kept for compatibility with the already trained complete-model checkpoint.
ARCHITECTURE_VERSION = "relation_mask_v2"


def validate_enabled_relations(values: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    requested = tuple(values or RELATIONS)
    unknown = [name for name in requested if name not in RELATIONS]
    if unknown:
        raise ValueError(f"Unknown relations: {unknown}. Valid relations: {RELATIONS}")
    if not requested:
        raise ValueError("At least one relation must be enabled for RelationHTGAT")
    if len(set(requested)) != len(requested):
        raise ValueError(f"enabled_relations contains duplicates: {requested}")
    # Always use the canonical order so checkpoints and result columns are stable.
    return tuple(name for name in RELATIONS if name in requested)


def build_relation_availability(
    relations: dict[str, dict],
    num_nodes: int,
    device: torch.device,
    relation_names: tuple[str, ...] = RELATIONS,
) -> torch.Tensor:
    """Return a [node, enabled_relation] incoming-message availability mask."""
    columns: list[torch.Tensor] = []
    for relation in relation_names:
        active = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        target_index = relations[relation]["edge_index"][1]
        if target_index.numel() > 0:
            active[target_index] = True
        columns.append(active)
    return torch.stack(columns, dim=1)


def expand_relation_columns(
    values: torch.Tensor, relation_names: tuple[str, ...]
) -> torch.Tensor:
    """Expand enabled-relation columns to the canonical four-relation layout."""
    if relation_names == RELATIONS:
        return values
    expanded = values.new_zeros((values.shape[0], len(RELATIONS)))
    for source_index, relation in enumerate(relation_names):
        expanded[:, RELATIONS.index(relation)] = values[:, source_index]
    return expanded


class NodeFeatureCNN(nn.Module):
    """Represent eight factors as eight tokens, then apply the retained 1D CNN."""

    def __init__(
        self,
        num_landuse_classes: int,
        num_continuous_features: int = 7,
        token_dim: int = 8,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_continuous_features = num_continuous_features
        self.landuse_embedding = nn.Embedding(num_landuse_classes, token_dim)
        self.continuous_scale = nn.Parameter(
            torch.empty(num_continuous_features, token_dim)
        )
        self.continuous_bias = nn.Parameter(
            torch.zeros(num_continuous_features, token_dim)
        )
        nn.init.xavier_uniform_(self.continuous_scale)

        self.conv = nn.Sequential(
            nn.Conv1d(token_dim, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.projection = nn.Linear(64 * (num_continuous_features + 1), hidden_dim)

    def forward(
        self, continuous_x: torch.Tensor, landuse_index: torch.Tensor
    ) -> torch.Tensor:
        if continuous_x.shape[1] != self.num_continuous_features:
            raise ValueError(
                f"Expected {self.num_continuous_features} continuous features, "
                f"got {continuous_x.shape[1]}"
            )
        landuse_token = self.landuse_embedding(landuse_index).unsqueeze(1)
        continuous_tokens = (
            continuous_x.unsqueeze(-1) * self.continuous_scale.unsqueeze(0)
            + self.continuous_bias.unsqueeze(0)
        )
        tokens = torch.cat([landuse_token, continuous_tokens], dim=1)
        encoded = self.conv(tokens.transpose(1, 2))
        return self.projection(encoded.flatten(start_dim=1))


class NodeFeatureLinear(nn.Module):
    """CNN ablation: retain land-use embedding but remove all convolutions."""

    def __init__(
        self,
        num_landuse_classes: int,
        num_continuous_features: int = 7,
        embedding_dim: int = 8,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.landuse_embedding = nn.Embedding(num_landuse_classes, embedding_dim)
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim + num_continuous_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )

    def forward(
        self, continuous_x: torch.Tensor, landuse_index: torch.Tensor
    ) -> torch.Tensor:
        landuse = self.landuse_embedding(landuse_index)
        return self.projection(torch.cat([landuse, continuous_x], dim=1))


class EdgeAttributeEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.network(edge_attr)


class CrossRelationFusion(nn.Module):
    """Masked equal or node-wise adaptive fusion of relation representations."""

    def __init__(
        self,
        feature_dim: int,
        dropout: float,
        attention_dim: int = 32,
        relation_names: tuple[str, ...] = RELATIONS,
        fusion_mode: str = "adaptive",
        use_interaction: bool = False,
    ) -> None:
        super().__init__()
        if fusion_mode not in {"adaptive", "equal"}:
            raise ValueError("fusion_mode must be 'adaptive' or 'equal'")
        self.relation_names = relation_names
        self.fusion_mode = fusion_mode
        self.use_interaction = bool(use_interaction and fusion_mode == "adaptive")

        if self.fusion_mode == "adaptive":
            self.query = nn.Linear(feature_dim, attention_dim, bias=False)
            self.key = nn.Linear(feature_dim, attention_dim, bias=False)
            self.local_score = nn.Sequential(
                nn.Linear(feature_dim, attention_dim),
                nn.Tanh(),
                nn.Linear(attention_dim, 1),
            )
            self.relation_bias = nn.Parameter(torch.zeros(len(relation_names)))
            if self.use_interaction:
                self.interaction = nn.Parameter(torch.eye(len(relation_names)))

        self.residual_norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        relation_outputs: list[torch.Tensor],
        residual: torch.Tensor,
        availability: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stacked_outputs = torch.stack(relation_outputs, dim=1)
        available_float = availability.unsqueeze(-1).to(stacked_outputs.dtype)
        available_count = available_float.sum(dim=1).clamp_min(1.0)

        if self.fusion_mode == "equal":
            weights = availability.to(stacked_outputs.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            context = (stacked_outputs * available_float).sum(dim=1) / available_count
            query = self.query(context)
            keys = torch.stack([self.key(output) for output in relation_outputs], dim=1)
            local_scores = torch.cat(
                [self.local_score(output) for output in relation_outputs], dim=1
            )
            contextual_scores = (keys * query.unsqueeze(1)).sum(dim=-1) / math.sqrt(
                keys.shape[-1]
            )
            scores = (
                local_scores
                + contextual_scores
                + self.relation_bias.unsqueeze(0)
            )
            if self.use_interaction:
                normalized_keys = F.normalize(keys, p=2, dim=-1, eps=1e-8)
                similarities = torch.einsum(
                    "nrd,nsd->nrs", normalized_keys, normalized_keys
                )
                pair_availability = (
                    availability.unsqueeze(2) & availability.unsqueeze(1)
                ).to(similarities.dtype)
                pairwise_scores = (
                    similarities
                    * self.interaction.unsqueeze(0)
                    * pair_availability
                ).sum(dim=-1) / availability.sum(
                    dim=1, keepdim=True
                ).clamp_min(1).to(similarities.dtype)
                scores = scores + pairwise_scores

            masked_scores = scores.masked_fill(
                ~availability, torch.finfo(scores.dtype).min
            )
            weights = torch.softmax(masked_scores, dim=1)
            weights = weights * availability.to(weights.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)

        fused = (stacked_outputs * weights.unsqueeze(-1)).sum(dim=1)
        return self.residual_norm(residual + self.dropout(fused)), weights


class MultiRelationGATBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        edge_dims: dict[str, int],
        heads: int,
        dropout: float,
        edge_hidden_dim: int = 32,
        relation_names: tuple[str, ...] = RELATIONS,
        use_edge_attributes: bool = True,
        fusion_mode: str = "adaptive",
        use_relation_interaction: bool = False,
    ) -> None:
        super().__init__()
        if output_dim % heads != 0:
            raise ValueError("output_dim must be divisible by heads")
        self.relation_names = relation_names
        self.use_edge_attributes = use_edge_attributes
        self.edge_encoders = nn.ModuleDict(
            {
                relation: EdgeAttributeEncoder(edge_dims[relation], edge_hidden_dim)
                for relation in relation_names
            }
            if use_edge_attributes
            else {}
        )
        self.relation_gats = nn.ModuleDict(
            {
                relation: GATv2Conv(
                    input_dim,
                    output_dim // heads,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    add_self_loops=False,
                    edge_dim=edge_hidden_dim if use_edge_attributes else None,
                    share_weights=False,
                )
                for relation in relation_names
            }
        )
        self.relation_norms = nn.ModuleDict(
            {relation: nn.LayerNorm(output_dim) for relation in relation_names}
        )
        self.residual_projection = (
            nn.Identity() if input_dim == output_dim else nn.Linear(input_dim, output_dim)
        )
        self.fusion = CrossRelationFusion(
            output_dim,
            dropout,
            relation_names=relation_names,
            fusion_mode=fusion_mode,
            use_interaction=use_relation_interaction,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        relations: dict[str, dict],
        availability: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for relation in self.relation_names:
            graph = relations[relation]
            if self.use_edge_attributes:
                encoded_edge_attr = self.edge_encoders[relation](graph["edge_attr"])
                relation_x = self.relation_gats[relation](
                    x, graph["edge_index"], encoded_edge_attr
                )
            else:
                relation_x = self.relation_gats[relation](x, graph["edge_index"])
            relation_x = self.relation_norms[relation](F.elu(relation_x))
            outputs.append(self.dropout(relation_x))
        residual = self.residual_projection(x)
        fused, weights = self.fusion(outputs, residual, availability)
        return F.elu(fused), weights


class RelationHTGAT(nn.Module):
    def __init__(
        self,
        edge_dims: dict[str, int],
        num_landuse_classes: int,
        num_continuous_features: int = 7,
        hidden: int = 256,
        heads: int = 4,
        dropout: float = 0.1,
        use_cnn: bool = True,
        use_edge_attributes: bool = True,
        fusion_mode: str = "adaptive",
        use_relation_interaction: bool = False,
        enabled_relations: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.enabled_relations = validate_enabled_relations(enabled_relations)
        self.use_cnn = bool(use_cnn)
        self.use_edge_attributes = bool(use_edge_attributes)
        self.fusion_mode = fusion_mode
        self.use_relation_interaction = bool(
            use_relation_interaction and fusion_mode == "adaptive"
        )
        missing = [
            relation for relation in self.enabled_relations if relation not in edge_dims
        ]
        if missing:
            raise ValueError(f"Missing edge dimensions for relations: {missing}")

        encoder_class = NodeFeatureCNN if self.use_cnn else NodeFeatureLinear
        self.node_encoder = encoder_class(
            num_landuse_classes=num_landuse_classes,
            num_continuous_features=num_continuous_features,
            hidden_dim=hidden,
        )
        block_arguments = {
            "edge_dims": edge_dims,
            "dropout": dropout,
            "relation_names": self.enabled_relations,
            "use_edge_attributes": self.use_edge_attributes,
            "fusion_mode": fusion_mode,
            "use_relation_interaction": self.use_relation_interaction,
        }
        self.blocks = nn.ModuleList(
            [
                MultiRelationGATBlock(hidden, hidden, heads=heads, **block_arguments),
                MultiRelationGATBlock(hidden, hidden, heads=heads, **block_arguments),
                MultiRelationGATBlock(hidden, 16, heads=1, **block_arguments),
            ]
        )
        self.output = nn.Linear(16, 1)
        self.display_name = "RelationHTGAT"
        self.has_relation_diagnostics = True

    def forward(
        self,
        continuous_x: torch.Tensor,
        landuse_index: torch.Tensor,
        relations: dict[str, dict],
        return_attention: bool = False,
        return_all_attention: bool = False,
    ):
        availability = build_relation_availability(
            relations,
            num_nodes=continuous_x.shape[0],
            device=continuous_x.device,
            relation_names=self.enabled_relations,
        )
        x = self.node_encoder(continuous_x, landuse_index)
        layer_relation_weights: list[torch.Tensor] = []
        for block in self.blocks:
            x, weights = block(x, relations, availability)
            layer_relation_weights.append(
                expand_relation_columns(weights, self.enabled_relations)
            )
        logits = self.output(x).squeeze(-1)
        full_availability = expand_relation_columns(
            availability, self.enabled_relations
        ).bool()
        if return_all_attention:
            return logits, {
                "layer_weights": layer_relation_weights,
                "final_weights": layer_relation_weights[-1],
                "availability": full_availability,
            }
        if return_attention:
            return logits, layer_relation_weights[-1]
        return logits


class MergedCNNGAT(nn.Module):
    """Updated previous formulation: one coalesced edge set and no edge attributes."""

    def __init__(
        self,
        num_landuse_classes: int,
        num_continuous_features: int = 7,
        hidden: int = 256,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_encoder = NodeFeatureCNN(
            num_landuse_classes=num_landuse_classes,
            num_continuous_features=num_continuous_features,
            hidden_dim=hidden,
        )
        self.gats = nn.ModuleList(
            [
                GATv2Conv(
                    hidden,
                    hidden // heads,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    add_self_loops=True,
                ),
                GATv2Conv(
                    hidden,
                    hidden // heads,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    add_self_loops=True,
                ),
                GATv2Conv(
                    hidden,
                    16,
                    heads=1,
                    concat=True,
                    dropout=dropout,
                    add_self_loops=True,
                ),
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden), nn.LayerNorm(hidden), nn.LayerNorm(16)]
        )
        self.residuals = nn.ModuleList(
            [nn.Identity(), nn.Identity(), nn.Linear(hidden, 16)]
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(16, 1)
        self.display_name = "MergedCNNGAT"
        self.has_relation_diagnostics = False

    def forward(
        self,
        continuous_x: torch.Tensor,
        landuse_index: torch.Tensor,
        relations: dict[str, dict],
        return_attention: bool = False,
        return_all_attention: bool = False,
    ):
        edge_index = relations["merged"]["edge_index"]
        x = self.node_encoder(continuous_x, landuse_index)
        for gat, norm, residual in zip(self.gats, self.norms, self.residuals):
            x = F.elu(norm(gat(x, edge_index) + residual(x)))
            x = self.dropout(x)
        logits = self.output(x).squeeze(-1)
        if return_attention or return_all_attention:
            return logits, None
        return logits


class NodeClassifierHead(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 16),
            nn.ELU(),
            nn.Linear(16, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


class CNNNoGraph(nn.Module):
    """Graph ablation: retain the exact token CNN, then classify nodes independently."""

    def __init__(
        self,
        num_landuse_classes: int,
        num_continuous_features: int = 7,
        hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_encoder = NodeFeatureCNN(
            num_landuse_classes=num_landuse_classes,
            num_continuous_features=num_continuous_features,
            hidden_dim=hidden,
        )
        self.head = NodeClassifierHead(hidden, hidden, dropout)
        self.display_name = "CNNNoGraph"
        self.has_relation_diagnostics = False

    def forward(
        self,
        continuous_x: torch.Tensor,
        landuse_index: torch.Tensor,
        relations: dict[str, dict] | None = None,
        return_attention: bool = False,
        return_all_attention: bool = False,
    ):
        logits = self.head(self.node_encoder(continuous_x, landuse_index))
        if return_attention or return_all_attention:
            return logits, None
        return logits


class MLPBaseline(nn.Module):
    """Node-only MLP using one-hot land use and the seven scaled continuous factors."""

    def __init__(
        self,
        num_landuse_classes: int,
        num_continuous_features: int = 7,
        hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_landuse_classes = num_landuse_classes
        self.head = NodeClassifierHead(
            num_landuse_classes + num_continuous_features, hidden, dropout
        )
        self.display_name = "MLP"
        self.has_relation_diagnostics = False

    def forward(
        self,
        continuous_x: torch.Tensor,
        landuse_index: torch.Tensor,
        relations: dict[str, dict] | None = None,
        return_attention: bool = False,
        return_all_attention: bool = False,
    ):
        landuse = F.one_hot(
            landuse_index, num_classes=self.num_landuse_classes
        ).to(continuous_x.dtype)
        logits = self.head(torch.cat([landuse, continuous_x], dim=1))
        if return_attention or return_all_attention:
            return logits, None
        return logits
