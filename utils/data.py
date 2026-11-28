from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


RELATIONS = ("surface", "drainage", "river", "adjacency")
FEATURES = (
    "Main_Landuse",
    "Elevation",
    "NDVI",
    "P24P",
    "FP",
    "TPI",
    "Avg_Building_Height",
    "Pipe_Density",
)
CONTINUOUS_FEATURES = FEATURES[1:]
LANDUSE_CLASSES = (
    "Building",
    "Grassland",
    "Road",
    "Bare_Land",
    "Water",
    "Impervious_Surface",
    "Shrub",
    "Forest",
    "Other",
)
LANDUSE_TO_INDEX = {name: index for index, name in enumerate(LANDUSE_CLASSES)}
PARTITIONS = ("train", "tune", "test")


@dataclass(frozen=True)
class EdgeSpec:
    filename: str
    source_column: str
    target_column: str
    attribute_columns: tuple[str, ...]
    binary_columns: tuple[str, ...] = ()
    make_bidirectional: bool = False


EDGE_SPECS = {
    "surface": EdgeSpec(
        filename="surface_edges.csv.gz",
        source_column="source_id",
        target_column="target_id",
        attribute_columns=(
            "d8_cell_count",
            "d8_direction_confidence",
            "flow_accumulation_log1p",
            "elevation_drop",
            "positive_elevation_drop",
            "adverse_mean_elevation_flag",
            "slope",
            "distance",
            "roughness",
            "road_flag",
            "road_height_diff",
            "impervious_fraction",
            "green_fraction",
            "ndvi",
            "infiltration_proxy",
        ),
        binary_columns=("adverse_mean_elevation_flag", "road_flag"),
    ),
    "drainage": EdgeSpec(
        filename="drainage_edges.csv.gz",
        source_column="source_id",
        target_column="target_id",
        attribute_columns=(
            "pipe_count",
            "total_pipe_length_m",
            "mean_pipe_length_m",
            "equivalent_diameter_m",
            "total_cross_section_area_m2",
            "positive_slope",
            "adverse_slope_fraction",
            "manning_n",
            "hydraulic_radius_m",
            "capacity_proxy_log1p",
            "distance_m",
        ),
    ),
    "river": EdgeSpec(
        filename="river_edges.csv.gz",
        source_column="source_id",
        target_column="target_id",
        attribute_columns=(
            "river_length",
            "width",
            "depth",
            "area",
            "slope",
            "manning_n",
            "hydraulic_radius",
            "capacity_proxy_log1p",
            "distance",
            "connection_type_code",
            "outfall_count",
            "outfall_pipe_capacity_log1p",
            "backflow_allowed",
        ),
        binary_columns=("connection_type_code", "outfall_count", "backflow_allowed"),
    ),
    "adjacency": EdgeSpec(
        filename="adjacency_edges.csv.gz",
        source_column="source_grid",
        target_column="target_grid",
        attribute_columns=("shared_edge_length_m", "boundary_type"),
        make_bidirectional=True,
    ),
}


def _read_nodes(path: str | Path) -> pd.DataFrame:
    node_path = Path(path).resolve()
    required = ["ID", *FEATURES]
    frame = pd.read_csv(node_path, usecols=required)
    frame["ID"] = frame["ID"].astype(np.int64)
    frame["Main_Landuse"] = frame["Main_Landuse"].fillna("Other").astype(str)
    unknown = sorted(set(frame["Main_Landuse"]) - set(LANDUSE_CLASSES))
    if unknown:
        raise ValueError(f"Unknown English land-use classes in {node_path}: {unknown}")
    if frame["ID"].duplicated().any():
        raise ValueError(f"Node IDs must be unique: {node_path}")
    return frame


def _fit_node_scaling(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    statistics: dict[str, dict[str, float]] = {}
    for column in CONTINUOUS_FEATURES:
        series = pd.to_numeric(frame[column], errors="coerce")
        median = float(series.median())
        filled = series.fillna(median)
        q25 = float(filled.quantile(0.25))
        q75 = float(filled.quantile(0.75))
        scale = q75 - q25
        if not np.isfinite(scale) or scale < 1e-8:
            scale = float(filled.std())
        if not np.isfinite(scale) or scale < 1e-8:
            scale = 1.0
        statistics[column] = {"median": median, "scale": float(scale)}
    return statistics


def _transform_nodes(
    frame: pd.DataFrame, statistics: dict[str, dict[str, float]]
) -> np.ndarray:
    values = np.empty((len(frame), len(CONTINUOUS_FEATURES)), dtype=np.float32)
    for index, column in enumerate(CONTINUOUS_FEATURES):
        if column not in statistics:
            raise ValueError(f"Missing source node scaling for {column}")
        median = float(statistics[column]["median"])
        scale = float(statistics[column]["scale"])
        series = pd.to_numeric(frame[column], errors="coerce").fillna(median)
        values[:, index] = (
            (series.to_numpy(dtype=np.float32) - median) / scale
        ).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Transformed node features contain NaN or infinite values")
    return values


def _fit_edge_scaling(
    values: np.ndarray, spec: EdgeSpec
) -> dict[str, dict[str, float]]:
    statistics: dict[str, dict[str, float]] = {}
    binary = set(spec.binary_columns)
    for index, column in enumerate(spec.attribute_columns):
        vector = values[:, index] if len(values) else np.empty(0, dtype=np.float32)
        if len(vector) and not np.isfinite(vector).all():
            raise ValueError(f"Training edge field {column} contains NaN or infinity")
        if column in binary:
            statistics[column] = {"median": 0.0, "scale": 1.0, "binary": 1.0}
            continue
        if not len(vector):
            statistics[column] = {"median": 0.0, "scale": 1.0, "binary": 0.0}
            continue
        median = float(np.median(vector))
        q25, q75 = np.percentile(vector, [25, 75])
        scale = float(q75 - q25)
        if not np.isfinite(scale) or scale < 1e-8:
            standard_deviation = float(np.std(vector))
            scale = standard_deviation if standard_deviation >= 1e-8 else 1.0
        statistics[column] = {"median": median, "scale": scale, "binary": 0.0}
    return statistics


def _transform_edges(
    values: np.ndarray,
    spec: EdgeSpec,
    statistics: dict[str, dict[str, float]],
) -> np.ndarray:
    transformed = values.astype(np.float32, copy=True)
    if not len(transformed):
        return transformed
    if not np.isfinite(transformed).all():
        raise ValueError("Raw edge attributes contain NaN or infinite values")
    for index, column in enumerate(spec.attribute_columns):
        if column not in statistics:
            raise ValueError(f"Missing source edge scaling for {column}")
        if bool(statistics[column].get("binary", 0.0)):
            continue
        transformed[:, index] = (
            transformed[:, index] - float(statistics[column]["median"])
        ) / float(statistics[column]["scale"])
    return transformed


def _relation_tensor(
    frame: pd.DataFrame,
    raw_attributes: np.ndarray,
    spec: EdgeSpec,
    local_index: dict[int, int],
    scaling: dict[str, dict[str, float]],
) -> dict:
    if frame.empty:
        return {
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "edge_attr": torch.empty(
                (0, len(spec.attribute_columns)), dtype=torch.float32
            ),
            "physical_edges": 0,
            "message_edges": 0,
        }
    source = frame[spec.source_column].map(local_index)
    target = frame[spec.target_column].map(local_index)
    if source.isna().any() or target.isna().any():
        raise ValueError("Local relation index mapping failed")
    edge_index = np.vstack(
        [source.to_numpy(dtype=np.int64), target.to_numpy(dtype=np.int64)]
    )
    edge_attributes = _transform_edges(raw_attributes, spec, scaling)
    physical_edges = int(edge_index.shape[1])
    if spec.make_bidirectional:
        edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)
        edge_attributes = np.concatenate([edge_attributes, edge_attributes], axis=0)
    return {
        "edge_index": torch.from_numpy(edge_index).long(),
        "edge_attr": torch.from_numpy(edge_attributes).float(),
        "physical_edges": physical_edges,
        "message_edges": int(edge_index.shape[1]),
    }


def load_spatial_fold(
    node_path: str | Path,
    relation_dir: str | Path,
    samples_path: str | Path,
    roles_path: str | Path,
) -> dict:
    """Load one leakage-controlled source fold.

    Only the `ID` and hard binary `label` columns are read from the sample
    file. Any historical soft-target or sample-weight columns are therefore
    structurally incapable of entering model fitting.
    """
    nodes = _read_nodes(node_path)
    roles = pd.read_csv(roles_path, usecols=["ID", "role"])
    samples = pd.read_csv(samples_path, usecols=["ID", "label"])
    roles["ID"] = roles["ID"].astype(np.int64)
    samples["ID"] = samples["ID"].astype(np.int64)
    samples["label"] = samples["label"].astype(int)
    if not set(samples["label"]).issubset({0, 1}):
        raise ValueError("Source labels must be hard binary values")
    nodes = nodes.merge(roles, on="ID", how="left", validate="one_to_one")
    nodes = nodes.merge(samples, on="ID", how="left", validate="one_to_one")
    nodes["role"] = nodes["role"].fillna("gap")
    if not set(nodes["role"]).issubset({*PARTITIONS, "gap"}):
        raise ValueError("Unknown source spatial-partition role")

    training_nodes = nodes[nodes["role"] == "train"]
    node_scaling = _fit_node_scaling(training_nodes)
    local_maps: dict[str, dict[int, int]] = {}
    partitions: dict[str, dict] = {}
    for partition_name in PARTITIONS:
        frame = nodes[nodes["role"] == partition_name].copy().reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"Spatial partition {partition_name} is empty")
        local_maps[partition_name] = {
            int(node_id): index for index, node_id in enumerate(frame["ID"])
        }
        sample_mask = frame["label"].notna().to_numpy()
        labels = frame["label"].fillna(0).to_numpy(dtype=np.float32)
        selected_labels = labels[sample_mask].astype(int)
        if set(np.unique(selected_labels)) != {0, 1}:
            raise ValueError(f"Partition {partition_name} must contain both classes")
        landuse_index = np.asarray(
            [LANDUSE_TO_INDEX[value] for value in frame["Main_Landuse"]],
            dtype=np.int64,
        )
        partitions[partition_name] = {
            "continuous_x": torch.from_numpy(_transform_nodes(frame, node_scaling)),
            "landuse_index": torch.from_numpy(landuse_index).long(),
            "y": torch.from_numpy(labels).float(),
            "sample_mask": torch.from_numpy(sample_mask).bool(),
            "ids": frame["ID"].to_numpy(dtype=np.int64),
            "relations": {},
            "sample_counts": {
                "total": int(sample_mask.sum()),
                "positive": int(selected_labels.sum()),
                "negative": int(len(selected_labels) - selected_labels.sum()),
            },
        }

    relation_root = Path(relation_dir).resolve()
    role_lookup = nodes.set_index("ID")["role"].to_dict()
    edge_scaling: dict[str, dict] = {}
    removed_edges: dict[str, int] = {}
    for relation_name in RELATIONS:
        spec = EDGE_SPECS[relation_name]
        required = [spec.source_column, spec.target_column, *spec.attribute_columns]
        edge_path = relation_root / spec.filename
        frame = pd.read_csv(edge_path, usecols=required)
        source_role = frame[spec.source_column].map(role_lookup)
        target_role = frame[spec.target_column].map(role_lookup)
        same_partition = source_role.eq(target_role) & source_role.isin(PARTITIONS)
        removed_edges[relation_name] = int((~same_partition).sum())

        selected_frames: dict[str, pd.DataFrame] = {}
        raw_attributes: dict[str, np.ndarray] = {}
        for partition_name in PARTITIONS:
            selected = frame.loc[
                same_partition & source_role.eq(partition_name)
            ].copy()
            selected_frames[partition_name] = selected
            raw_attributes[partition_name] = selected[
                list(spec.attribute_columns)
            ].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        scaling = _fit_edge_scaling(raw_attributes["train"], spec)
        edge_scaling[relation_name] = scaling
        for partition_name in PARTITIONS:
            partitions[partition_name]["relations"][relation_name] = _relation_tensor(
                selected_frames[partition_name],
                raw_attributes[partition_name],
                spec,
                local_maps[partition_name],
                scaling,
            )
        del frame, selected_frames, raw_attributes

    return {
        "partitions": partitions,
        "features": list(FEATURES),
        "continuous_features": list(CONTINUOUS_FEATURES),
        "landuse_classes": list(LANDUSE_CLASSES),
        "node_scaling": node_scaling,
        "edge_scaling": edge_scaling,
        "cross_boundary_edges_removed": removed_edges,
    }


def read_external_raw(
    node_path: str | Path, relation_dir: str | Path, coordinate_path: str | Path
) -> dict:
    nodes = _read_nodes(node_path)
    ids = nodes["ID"].to_numpy(dtype=np.int64)
    id_to_index = {int(node_id): index for index, node_id in enumerate(ids)}
    relation_root = Path(relation_dir).resolve()
    relations: dict[str, dict] = {}
    for relation_name in RELATIONS:
        spec = EDGE_SPECS[relation_name]
        required = [spec.source_column, spec.target_column, *spec.attribute_columns]
        frame = pd.read_csv(relation_root / spec.filename, usecols=required)
        source = frame[spec.source_column].map(id_to_index)
        target = frame[spec.target_column].map(id_to_index)
        if source.isna().any() or target.isna().any():
            raise ValueError(f"External {relation_name} edges reference unknown node IDs")
        raw_attributes = frame[list(spec.attribute_columns)].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float32)
        if not np.isfinite(raw_attributes).all():
            raise ValueError(f"External {relation_name} attributes contain NaN or infinity")
        relations[relation_name] = {
            "edge_index": np.vstack(
                [source.to_numpy(dtype=np.int64), target.to_numpy(dtype=np.int64)]
            ),
            "edge_attr": raw_attributes,
        }
    coordinates = pd.read_csv(coordinate_path, usecols=["ID", "Central_X", "Central_Y"])
    coordinates["ID"] = coordinates["ID"].astype(np.int64)
    coordinates = coordinates.set_index("ID").loc[ids].reset_index()
    return {
        "ids": ids,
        "id_to_index": id_to_index,
        "nodes": nodes,
        "coordinates": coordinates,
        "relations": relations,
    }


def transform_external(raw: dict, checkpoint: dict) -> dict:
    nodes = raw["nodes"]
    continuous_x = _transform_nodes(nodes, checkpoint["node_scaling"])
    landuse_index = np.asarray(
        [LANDUSE_TO_INDEX[value] for value in nodes["Main_Landuse"]],
        dtype=np.int64,
    )
    transformed_relations: dict[str, dict] = {}
    for relation_name in RELATIONS:
        spec = EDGE_SPECS[relation_name]
        raw_relation = raw["relations"][relation_name]
        edge_index = raw_relation["edge_index"]
        edge_attributes = _transform_edges(
            raw_relation["edge_attr"], spec, checkpoint["edge_scaling"][relation_name]
        )
        if spec.make_bidirectional:
            edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)
            edge_attributes = np.concatenate([edge_attributes, edge_attributes], axis=0)
        transformed_relations[relation_name] = {
            "edge_index": torch.from_numpy(edge_index).long(),
            "edge_attr": torch.from_numpy(edge_attributes).float(),
        }
    return {
        "continuous_x": torch.from_numpy(continuous_x).float(),
        "landuse_index": torch.from_numpy(landuse_index).long(),
        "relations": transformed_relations,
    }
