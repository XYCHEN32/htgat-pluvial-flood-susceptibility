from __future__ import annotations

import argparse
import gc
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import t as student_t

from models import RelationHTGAT
from utils.data import CONTINUOUS_FEATURES, LANDUSE_CLASSES, read_external_raw, transform_external
from utils.metrics import compute_binary_metrics


ROOT = Path(__file__).resolve().parent


def select_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def discover_checkpoints(root: Path) -> list[Path]:
    paths = sorted(root.glob("fold_*/repeat_*_seed_*/best_model.pth"))
    identities = []
    for path in paths:
        checkpoint = load_checkpoint(path, torch.device("cpu"))
        metadata = checkpoint.get("metadata", {})
        identity = (
            int(metadata.get("outer_fold", -1)),
            int(metadata.get("repeat", -1)),
            int(metadata.get("model_seed", -1)),
        )
        identities.append(identity)
    if len(paths) != 25 or len(set(identities)) != 25:
        raise ValueError(
            f"Expected 25 unique source checkpoints (5 folds x 5 repeats), found {len(paths)}"
        )
    if {item[0] for item in identities} != set(range(5)):
        raise ValueError("Source checkpoints do not cover all five spatial folds")
    if {item[1] for item in identities} != set(range(1, 6)):
        raise ValueError("Source checkpoints do not cover all five repeats")
    return paths


def run_checkpoint(path: Path, raw: dict, device: torch.device) -> tuple[dict, np.ndarray]:
    checkpoint = load_checkpoint(path, torch.device("cpu"))
    if checkpoint.get("features") != [
        "Main_Landuse",
        "Elevation",
        "NDVI",
        "P24P",
        "FP",
        "TPI",
        "Avg_Building_Height",
        "Pipe_Density",
    ]:
        raise ValueError(f"Checkpoint feature order does not match the manuscript: {path}")
    graph = transform_external(raw, checkpoint)
    specification = checkpoint["model_spec"]
    model = RelationHTGAT(
        edge_dims={name: int(item["edge_attr"].shape[1]) for name, item in graph["relations"].items()},
        num_landuse_classes=len(LANDUSE_CLASSES),
        num_continuous_features=int(graph["continuous_x"].shape[1]),
        hidden=int(specification["hidden_dim"]),
        heads=int(specification["gat_heads"]),
        dropout=float(specification["dropout"]),
        use_cnn=bool(specification["use_cnn"]),
        use_edge_attributes=bool(specification["use_edge_attributes"]),
        fusion_mode=str(specification["fusion_mode"]),
        use_relation_interaction=bool(specification["use_relation_interaction"]),
        enabled_relations=tuple(specification["enabled_relations"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    continuous_x = graph["continuous_x"].to(device)
    landuse_index = graph["landuse_index"].to(device)
    relations = {
        name: {
            "edge_index": value["edge_index"].to(device),
            "edge_attr": value["edge_attr"].to(device),
        }
        for name, value in graph["relations"].items()
    }
    with torch.inference_mode():
        logits = model(continuous_x, landuse_index, relations)
        if isinstance(logits, tuple):
            logits = logits[0]
        probability = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
    identity = {
        "fold": int(checkpoint["metadata"]["outer_fold"]),
        "repeat": int(checkpoint["metadata"]["repeat"]),
        "model_seed": int(checkpoint["metadata"]["model_seed"]),
        "threshold": float(checkpoint["threshold"]),
    }
    del model, graph, continuous_x, landuse_index, relations, logits, checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return identity, probability


def build_matched_controls(raw: dict, points: pd.DataFrame) -> pd.DataFrame:
    """Create the five local background grids specified in the manuscript."""
    coordinates = raw["coordinates"][["Central_X", "Central_Y"]].to_numpy(float)
    node_tree = cKDTree(coordinates)
    point_coordinates = points[["x", "y"]].to_numpy(float)
    point_tree = cKDTree(point_coordinates)
    nodes = raw["nodes"].reset_index(drop=True)

    numeric = nodes[list(CONTINUOUS_FEATURES)].apply(pd.to_numeric, errors="coerce")
    median = numeric.median()
    filled = numeric.fillna(median)
    scale = filled.quantile(0.75) - filled.quantile(0.25)
    scale = scale.mask((~np.isfinite(scale)) | (scale.abs() < 1e-8), filled.std())
    scale = scale.mask((~np.isfinite(scale)) | (scale.abs() < 1e-8), 1.0)
    standardized = ((filled - median) / scale).to_numpy(dtype=np.float32)
    point_grid_indices = points["grid_id"].map(raw["id_to_index"])
    if point_grid_indices.isna().any():
        raise ValueError("An observed external point references an unknown grid ID")
    point_grid_indices = point_grid_indices.to_numpy(np.int64)
    point_grid_set = set(point_grid_indices.tolist())

    rows = []
    for point_row, point_index in zip(points.itertuples(index=False), point_grid_indices):
        candidate = np.asarray(
            node_tree.query_ball_point([float(point_row.x), float(point_row.y)], r=500.0),
            dtype=np.int64,
        )
        local_distance = np.linalg.norm(
            coordinates[candidate] - np.asarray([point_row.x, point_row.y]), axis=1
        )
        distance_to_any_point = point_tree.query(coordinates[candidate], k=1)[0]
        same_landuse = (
            nodes.iloc[candidate]["Main_Landuse"].to_numpy()
            == nodes.iloc[point_index]["Main_Landuse"]
        )
        keep = (
            (local_distance >= 300.0)
            & (local_distance <= 500.0)
            & (distance_to_any_point > 150.0)
            & same_landuse
            & np.asarray([index not in point_grid_set for index in candidate])
        )
        eligible = candidate[keep]
        if len(eligible) < 5:
            raise ValueError(
                f"Point {point_row.point_id} has only {len(eligible)} valid matched backgrounds"
            )
        feature_distance = np.linalg.norm(
            standardized[eligible] - standardized[point_index], axis=1
        )
        order = np.lexsort((raw["ids"][eligible], feature_distance))[:5]
        selected = eligible[order]
        for rank, selected_index in enumerate(selected, 1):
            rows.append(
                {
                    "point_id": int(point_row.point_id),
                    "point_grid_id": int(point_row.grid_id),
                    "control_rank": rank,
                    "control_grid_id": int(raw["ids"][selected_index]),
                    "distance_m": float(
                        np.linalg.norm(coordinates[selected_index] - [point_row.x, point_row.y])
                    ),
                    "standardized_feature_distance": float(
                        np.linalg.norm(standardized[selected_index] - standardized[point_index])
                    ),
                    "landuse": str(nodes.iloc[selected_index]["Main_Landuse"]),
                }
            )
    return pd.DataFrame(rows)


def confidence_interval(values: np.ndarray) -> dict[str, float | int]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if not len(clean):
        return {"n_repeats": 0, "mean": np.nan, "sd": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    mean = float(clean.mean())
    standard_deviation = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    half_width = (
        float(student_t.ppf(0.975, len(clean) - 1) * standard_deviation / math.sqrt(len(clean)))
        if len(clean) > 1
        else 0.0
    )
    return {
        "n_repeats": int(len(clean)),
        "mean": mean,
        "sd": standard_deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def evaluate_external(
    raw: dict,
    repeat_predictions: dict[int, dict],
    output_directory: Path,
) -> None:
    evaluation_directory = ROOT / "data" / "external" / "evaluation"
    sample_files = sorted(evaluation_directory.glob("samples_draw_*.csv.gz"))
    if len(sample_files) != 5:
        raise ValueError(f"Expected five external evaluation draws, found {len(sample_files)}")
    metric_rows = []
    for repeat, values in sorted(repeat_predictions.items()):
        probability = values["probability"]
        threshold = values["threshold"]
        for sample_path in sample_files:
            sample = pd.read_csv(sample_path, usecols=["ID", "label"])
            indices = sample["ID"].map(raw["id_to_index"])
            if indices.isna().any():
                raise ValueError(f"Unknown node ID in {sample_path}")
            metrics = compute_binary_metrics(
                sample["label"].to_numpy(int),
                probability[indices.to_numpy(np.int64)],
                threshold,
            )
            metric_rows.append(
                {
                    "repeat": repeat,
                    "model_seed": values["model_seed"],
                    "negative_draw": int(sample_path.stem.split("_")[-1].split(".")[0]),
                    "source_threshold_mean": threshold,
                    **metrics,
                }
            )
    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(output_directory / "external_metrics_by_repeat_and_draw.csv", index=False)
    report_metrics = ["auc", "pr_auc", "f1", "sensitivity", "specificity", "balanced_accuracy"]
    repeat_means = metrics_frame.groupby(["repeat", "model_seed"], as_index=False)[report_metrics].mean()
    repeat_means.to_csv(output_directory / "external_metrics_by_repeat.csv", index=False)
    summary_rows = []
    for metric in report_metrics:
        summary_rows.append({"metric": metric, **confidence_interval(repeat_means[metric].to_numpy())})
    pd.DataFrame(summary_rows).to_csv(output_directory / "external_metrics_summary_95ci.csv", index=False)

    points = pd.read_csv(evaluation_directory / "observed_points_to_grid.csv")
    controls = build_matched_controls(raw, points)
    controls.to_csv(output_directory / "matched_background_grids.csv", index=False)
    control_groups = controls.groupby("point_id")["control_grid_id"].apply(list).to_dict()
    point_rows = []
    point_summary_rows = []
    for repeat, values in sorted(repeat_predictions.items()):
        probability = values["probability"]
        top20_cutoff = float(np.quantile(probability, 0.80))
        repeat_details = []
        for point in points.itertuples(index=False):
            point_index = raw["id_to_index"][int(point.grid_id)]
            control_indices = [raw["id_to_index"][int(value)] for value in control_groups[int(point.point_id)]]
            point_fsi = float(probability[point_index])
            background_fsi = float(probability[control_indices].mean())
            repeat_details.append(
                {
                    "repeat": repeat,
                    "model_seed": values["model_seed"],
                    "point_id": int(point.point_id),
                    "point_grid_id": int(point.grid_id),
                    "point_FSI": point_fsi,
                    "matched_background_mean_FSI": background_fsi,
                    "local_FSI_contrast": point_fsi - background_fsi,
                    "in_external_top20_percent": int(point_fsi >= top20_cutoff),
                }
            )
        point_rows.extend(repeat_details)
        detail = pd.DataFrame(repeat_details)
        point_summary_rows.append(
            {
                "repeat": repeat,
                "model_seed": values["model_seed"],
                "mean_point_FSI": float(detail["point_FSI"].mean()),
                "mean_local_FSI_contrast": float(detail["local_FSI_contrast"].mean()),
                "top20_location_rate": float(detail["in_external_top20_percent"].mean()),
            }
        )
    pd.DataFrame(point_rows).to_csv(output_directory / "external_point_predictions.csv", index=False)
    point_summary = pd.DataFrame(point_summary_rows)
    point_summary.to_csv(output_directory / "external_point_metrics_by_repeat.csv", index=False)
    point_ci_rows = []
    for metric in ("mean_point_FSI", "mean_local_FSI_contrast", "top20_location_rate"):
        point_ci_rows.append({"metric": metric, **confidence_interval(point_summary[metric].to_numpy())})
    pd.DataFrame(point_ci_rows).to_csv(output_directory / "external_point_metrics_summary_95ci.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strict frozen HTGAT inference in the independent Tongzhou region"
    )
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "external")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    checkpoints = discover_checkpoints(args.checkpoints.resolve())
    print(f"Discovered {len(checkpoints)} frozen source checkpoints")
    if args.dry_run:
        return
    device = select_device(args.device)
    output_directory = args.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    raw = read_external_raw(
        ROOT / "data" / "external" / "node_features.csv.gz",
        ROOT / "data" / "external" / "relations",
        ROOT / "data" / "external" / "node_coordinates.csv.gz",
    )

    grouped_probability: defaultdict[int, list[np.ndarray]] = defaultdict(list)
    grouped_threshold: defaultdict[int, list[float]] = defaultdict(list)
    grouped_seed: dict[int, int] = {}
    for number, path in enumerate(checkpoints, 1):
        identity, probability = run_checkpoint(path, raw, device)
        grouped_probability[identity["repeat"]].append(probability)
        grouped_threshold[identity["repeat"]].append(identity["threshold"])
        grouped_seed[identity["repeat"]] = identity["model_seed"]
        print(
            f"[{number}/{len(checkpoints)}] fold={identity['fold']} "
            f"repeat={identity['repeat']} source_threshold={identity['threshold']:.2f}"
        )

    repeat_predictions: dict[int, dict] = {}
    for repeat in sorted(grouped_probability):
        if len(grouped_probability[repeat]) != 5:
            raise RuntimeError(f"Repeat {repeat} does not contain all five source folds")
        probability = np.mean(np.stack(grouped_probability[repeat]), axis=0).astype(np.float32)
        threshold = float(np.mean(grouped_threshold[repeat]))
        repeat_predictions[repeat] = {
            "probability": probability,
            "threshold": threshold,
            "model_seed": grouped_seed[repeat],
        }
        pd.DataFrame({"ID": raw["ids"], "FSI": probability}).to_csv(
            output_directory / f"external_FSI_repeat_{repeat}.csv.gz",
            index=False,
            compression="gzip",
        )
    overall_fsi = np.mean(
        np.stack([value["probability"] for value in repeat_predictions.values()]), axis=0
    )
    pd.DataFrame({"ID": raw["ids"], "FSI": overall_fsi}).to_csv(
        output_directory / "external_FSI_mean.csv.gz", index=False, compression="gzip"
    )

    # External labels are opened only after every frozen prediction is complete.
    evaluate_external(raw, repeat_predictions, output_directory)
    manifest = {
        "analysis": "strict frozen external inference and evaluation",
        "source_region": "Liangshui River right-bank area",
        "external_region": "Tongzhou",
        "fold_ensemble": "five source spatial-fold checkpoints averaged within each repeat",
        "repeat_count": 5,
        "external_training": False,
        "external_fine_tuning": False,
        "external_output_head_optimization": False,
        "external_threshold_tuning": False,
        "external_recalibration": False,
        "threshold_rule": "mean of the five source-validation thresholds within each repeat",
        "external_label_use": "evaluation only, after frozen inference",
        "primary_output": "raw FSI in [0, 1]",
    }
    (output_directory / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Completed strict frozen external inference: {output_directory}")


if __name__ == "__main__":
    main()
