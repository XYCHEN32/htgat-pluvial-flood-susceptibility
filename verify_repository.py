from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

from utils.data import EDGE_SPECS, FEATURES, LANDUSE_CLASSES


ROOT = Path(__file__).resolve().parent


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def check_python_syntax() -> None:
    for path in sorted(ROOT.rglob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def check_node_table(path: Path) -> set[int]:
    frame = pd.read_csv(path)
    expected = ["ID", *FEATURES]
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected node schema in {path}: {list(frame.columns)}")
    if frame["ID"].duplicated().any():
        raise ValueError(f"Duplicate node IDs in {path}")
    if not set(frame["Main_Landuse"]).issubset(set(LANDUSE_CLASSES)):
        raise ValueError(f"Non-English or unknown land-use class in {path}")
    return set(frame["ID"].astype(int))


def check_relations(directory: Path, node_ids: set[int]) -> dict[str, int]:
    counts = {}
    for name, specification in EDGE_SPECS.items():
        path = directory / specification.filename
        require(path)
        required = [
            specification.source_column,
            specification.target_column,
            *specification.attribute_columns,
        ]
        frame = pd.read_csv(path, usecols=required)
        if not set(frame[specification.source_column].astype(int)).issubset(node_ids):
            raise ValueError(f"Unknown source node in {path}")
        if not set(frame[specification.target_column].astype(int)).issubset(node_ids):
            raise ValueError(f"Unknown target node in {path}")
        counts[name] = int(len(frame))
    return counts


def check_source_samples(source_ids: set[int]) -> dict:
    positive_ids: set[int] = set()
    sample_files = sorted((ROOT / "data" / "source" / "samples").glob("fold_*/*.csv.gz"))
    if len(sample_files) != 25:
        raise ValueError(f"Expected 25 source sample files, found {len(sample_files)}")
    for path in sample_files:
        frame = pd.read_csv(path)
        if list(frame.columns) != ["ID", "label"]:
            raise ValueError(f"Only ID and hard label may be published: {path}")
        if set(frame["label"].unique()) != {0, 1}:
            raise ValueError(f"Labels must be binary in {path}")
        counts = frame["label"].value_counts()
        if int(counts[0]) != int(counts[1]):
            raise ValueError(f"Source sample table is not balanced 1:1: {path}")
        if not set(frame["ID"].astype(int)).issubset(source_ids):
            raise ValueError(f"Unknown source sample ID in {path}")
        positive_ids.update(frame.loc[frame["label"].eq(1), "ID"].astype(int))
    if len(positive_ids) != 3942:
        raise ValueError(
            f"Paper-aligned source positive universe must contain 3,942 grids, found {len(positive_ids)}"
        )

    split_files = sorted((ROOT / "data" / "source" / "splits").glob("fold_*_roles.csv.gz"))
    if len(split_files) != 5:
        raise ValueError(f"Expected five source split files, found {len(split_files)}")
    for path in split_files:
        frame = pd.read_csv(path, usecols=["ID", "role"])
        if set(frame["ID"].astype(int)) != source_ids:
            raise ValueError(f"Split table does not cover every source node: {path}")
        if not set(frame["role"]).issubset({"train", "tune", "test", "gap"}):
            raise ValueError(f"Unknown split role in {path}")
    return {"sample_files": len(sample_files), "positive_grid_universe": len(positive_ids)}


def check_point_grid_inventory(
    directory: Path,
    node_ids: set[int],
    expected_points: int,
    expected_positive_grids: int,
) -> dict:
    points_path = directory / "observed_points_to_grid.csv"
    positives_path = directory / "mapped_positive_grids.csv.gz"
    require(points_path)
    require(positives_path)

    points = pd.read_csv(points_path)
    expected_point_columns = ["point_id", "grid_id", "x", "y"]
    if list(points.columns) != expected_point_columns:
        raise ValueError(f"Unexpected observed-point schema in {points_path}")
    if len(points) != expected_points or points["point_id"].nunique() != expected_points:
        raise ValueError(
            f"Expected {expected_points} independent observed points in {points_path}"
        )
    if not set(points["grid_id"].astype(int)).issubset(node_ids):
        raise ValueError(f"An observed point references an unknown grid in {points_path}")

    positives = pd.read_csv(positives_path)
    expected_positive_columns = [
        "grid_id",
        "grid_x",
        "grid_y",
        "nearest_point_id",
        "distance_to_nearest_point_m",
    ]
    if list(positives.columns) != expected_positive_columns:
        raise ValueError(f"Unexpected mapped-positive schema in {positives_path}")
    if len(positives) != expected_positive_grids or positives["grid_id"].nunique() != expected_positive_grids:
        raise ValueError(
            f"Expected {expected_positive_grids} mapped positive grids in {positives_path}"
        )
    if not set(positives["grid_id"].astype(int)).issubset(node_ids):
        raise ValueError(f"A mapped positive references an unknown grid in {positives_path}")
    if not set(positives["nearest_point_id"].astype(int)).issubset(
        set(points["point_id"].astype(int))
    ):
        raise ValueError(f"A mapped positive references an unknown point in {positives_path}")
    if float(positives["distance_to_nearest_point_m"].max()) > 125.0001:
        raise ValueError(f"A mapped positive lies outside the 125 m definition: {positives_path}")
    if not set(points["grid_id"].astype(int)).issubset(
        set(positives["grid_id"].astype(int))
    ):
        raise ValueError(f"A point-containing grid is absent from {positives_path}")
    return {
        "observed_points": len(points),
        "mapped_positive_grids": len(positives),
        "maximum_mapping_distance_m": float(
            positives["distance_to_nearest_point_m"].max()
        ),
    }


def check_external_evaluation(external_ids: set[int]) -> dict:
    files = sorted((ROOT / "data" / "external" / "evaluation").glob("samples_draw_*.csv.gz"))
    if len(files) != 5:
        raise ValueError(f"Expected five external draws, found {len(files)}")
    for path in files:
        frame = pd.read_csv(path)
        if list(frame.columns) != ["ID", "label"]:
            raise ValueError(f"External evaluation table must contain only ID and label: {path}")
        counts = frame["label"].value_counts()
        if int(counts.get(1, 0)) != 3108 or int(counts.get(0, 0)) != 3108:
            raise ValueError(f"Unexpected external class counts in {path}: {counts.to_dict()}")
        if not set(frame["ID"].astype(int)).issubset(external_ids):
            raise ValueError(f"Unknown external sample ID in {path}")
    return {"evaluation_draws": len(files)}


def check_excluded_code() -> None:
    prohibited = {
        "run_regional_adaptation.py",
        "prepare_adaptation_samples.py",
        "output_head_calibrated_threshold",
        "frozen_calibrated_threshold",
        "fit_output_head",
    }
    python_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(ROOT.rglob("*.py"))
        if path.name != Path(__file__).name
    )
    for token in prohibited:
        if token in python_text or (ROOT / token).exists():
            raise ValueError(f"Excluded external-calibration implementation detected: {token}")


def main() -> None:
    required = [
        ROOT / "README.md",
        ROOT / "configs" / "paper_htgat.yaml",
        ROOT / "models" / "relation_htgat.py",
        ROOT / "train.py",
        ROOT / "external_inference.py",
        ROOT / "data" / "source" / "sampling_manifest.json",
        ROOT / "data" / "external" / "evaluation_manifest.json",
    ]
    for path in required:
        require(path)
    check_python_syntax()
    check_excluded_code()
    source_ids = check_node_table(ROOT / "data" / "source" / "node_features.csv.gz")
    external_ids = check_node_table(ROOT / "data" / "external" / "node_features.csv.gz")
    source_relation_counts = check_relations(ROOT / "data" / "source" / "relations", source_ids)
    external_relation_counts = check_relations(ROOT / "data" / "external" / "relations", external_ids)
    report = {
        "status": "passed",
        "source_nodes": len(source_ids),
        "external_nodes": len(external_ids),
        "source_relations": source_relation_counts,
        "external_relations": external_relation_counts,
        "source_samples": check_source_samples(source_ids),
        "source_point_grid_inventory": check_point_grid_inventory(
            ROOT / "data" / "source" / "evaluation",
            source_ids,
            expected_points=141,
            expected_positive_grids=3942,
        ),
        "external_evaluation": check_external_evaluation(external_ids),
        "external_point_grid_inventory": check_point_grid_inventory(
            ROOT / "data" / "external" / "evaluation",
            external_ids,
            expected_points=13,
            expected_positive_grids=3108,
        ),
        "external_calibration_code": False,
        "external_output_head_optimization_code": False,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
