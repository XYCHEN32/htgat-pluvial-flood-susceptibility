from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from models import ARCHITECTURE_VERSION, RELATIONS, RelationHTGAT
from utils.config import load_config
from utils.data import LANDUSE_CLASSES, load_spatial_fold
from utils.metrics import compute_binary_metrics, select_balanced_accuracy_threshold


ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(requested)
    if device.type == "cuda":
        memory_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if memory_gib < 16.0:
            print(
                f"Warning: detected {memory_gib:.1f} GiB of CUDA memory; "
                "the unchanged paper-scale model is recommended to use at least 16 GiB."
            )
    return device


def move_partition(partition: dict, device: torch.device) -> dict:
    return {
        "continuous_x": partition["continuous_x"].to(device),
        "landuse_index": partition["landuse_index"].to(device),
        "y": partition["y"].to(device),
        "sample_mask": partition["sample_mask"].to(device),
        "ids": partition["ids"],
        "relations": {
            relation: {
                "edge_index": graph["edge_index"].to(device),
                "edge_attr": graph["edge_attr"].to(device),
            }
            for relation, graph in partition["relations"].items()
        },
    }


def predict_partition(
    model: torch.nn.Module, partition: dict, loss_function: torch.nn.Module
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    with torch.inference_mode():
        logits = model(
            partition["continuous_x"],
            partition["landuse_index"],
            partition["relations"],
        )
        if isinstance(logits, tuple):
            logits = logits[0]
        selected_logits = logits[partition["sample_mask"]]
        selected_labels = partition["y"][partition["sample_mask"]]
        loss = float(loss_function(selected_logits, selected_labels).item())
        probability = torch.sigmoid(selected_logits).cpu().numpy()
        labels = selected_labels.cpu().numpy().astype(int)
    return loss, labels, probability


def threshold_from_tune(
    labels: np.ndarray, probability: np.ndarray, optimization: dict
) -> float:
    return select_balanced_accuracy_threshold(
        labels,
        probability,
        low=float(optimization["threshold_low"]),
        high=float(optimization["threshold_high"]),
        step=float(optimization["threshold_step"]),
    )


def train_one_job(
    config: dict,
    fold: int,
    repeat: dict,
    device: torch.device,
    output_root: Path,
) -> Path:
    repeat_number = int(repeat["repeat"])
    sampling_seed = int(repeat["sampling_seed"])
    model_seed = int(repeat["model_seed"])
    set_seed(model_seed)

    run_directory = (
        output_root / f"fold_{fold}" / f"repeat_{repeat_number}_seed_{model_seed}"
    )
    run_directory.mkdir(parents=True, exist_ok=True)
    samples_path = (
        ROOT
        / "data"
        / "source"
        / "samples"
        / f"fold_{fold}"
        / f"repeat_{repeat_number}_seed_{sampling_seed}.csv.gz"
    )
    roles_path = ROOT / "data" / "source" / "splits" / f"fold_{fold}_roles.csv.gz"
    data = load_spatial_fold(
        ROOT / "data" / "source" / "node_features.csv.gz",
        ROOT / "data" / "source" / "relations",
        samples_path,
        roles_path,
    )
    prepared = {
        name: move_partition(partition, device)
        for name, partition in data["partitions"].items()
    }

    model_configuration = config["model"]
    edge_dimensions = {
        relation: int(graph["edge_attr"].shape[1])
        for relation, graph in prepared["train"]["relations"].items()
    }
    model = RelationHTGAT(
        edge_dims=edge_dimensions,
        num_landuse_classes=len(LANDUSE_CLASSES),
        num_continuous_features=prepared["train"]["continuous_x"].shape[1],
        hidden=int(model_configuration["hidden_dim"]),
        heads=int(model_configuration["gat_heads"]),
        dropout=float(model_configuration["dropout"]),
        use_cnn=bool(model_configuration["use_cnn"]),
        use_edge_attributes=bool(model_configuration["use_edge_attributes"]),
        fusion_mode=str(model_configuration["fusion_mode"]),
        use_relation_interaction=bool(model_configuration["use_relation_interaction"]),
        enabled_relations=tuple(model_configuration["enabled_relations"]),
    ).to(device)

    optimization = config["optimization"]
    optimizer = Adam(
        model.parameters(),
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
    )
    scheduler = StepLR(
        optimizer,
        step_size=int(optimization["scheduler_step_size"]),
        gamma=float(optimization["scheduler_gamma"]),
    )
    train = prepared["train"]
    train_labels = train["y"][train["sample_mask"]]
    positive = train_labels.sum()
    negative = train_labels.numel() - positive
    loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=negative / (positive + 1e-8)
    )

    maximum_epochs = int(optimization["maximum_epochs"])
    validation_interval = int(optimization["validation_interval"])
    early_stopping_checks = int(optimization["early_stopping_checks"])
    minimum_delta = float(optimization["early_stopping_min_delta"])
    gradient_clip = float(optimization["gradient_clip_norm"])
    best_validation_loss = float("inf")
    best_checkpoint_f1 = -1.0
    best_checkpoint_loss = float("inf")
    checks_without_loss_improvement = 0
    history: list[dict] = []
    checkpoint_path = run_directory / "best_model.pth"
    started = time.perf_counter()

    for epoch in range(1, maximum_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train["continuous_x"], train["landuse_index"], train["relations"])
        if isinstance(logits, tuple):
            logits = logits[0]
        loss = loss_function(logits[train["sample_mask"]], train["y"][train["sample_mask"]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        scheduler.step()
        row = {"epoch": epoch, "train_loss": float(loss.item())}
        del logits, loss

        evaluate_now = epoch == 1 or epoch % validation_interval == 0 or epoch == maximum_epochs
        if evaluate_now:
            tune_loss, tune_labels, tune_probability = predict_partition(
                model, prepared["tune"], loss_function
            )
            threshold = threshold_from_tune(tune_labels, tune_probability, optimization)
            tune_metrics = compute_binary_metrics(tune_labels, tune_probability, threshold)
            tune_metrics["loss"] = tune_loss
            row.update(
                {
                    "tune_loss": tune_loss,
                    "tune_auc": tune_metrics["auc"],
                    "tune_pr_auc": tune_metrics["pr_auc"],
                    "tune_f1": tune_metrics["f1"],
                    "tune_balanced_accuracy": tune_metrics["balanced_accuracy"],
                    "threshold": threshold,
                }
            )

            if tune_loss < best_validation_loss - minimum_delta:
                best_validation_loss = tune_loss
                checks_without_loss_improvement = 0
            else:
                checks_without_loss_improvement += 1

            checkpoint_key = (float(tune_metrics["f1"]), -tune_loss)
            best_key = (best_checkpoint_f1, -best_checkpoint_loss)
            if checkpoint_key > best_key:
                best_checkpoint_f1 = float(tune_metrics["f1"])
                best_checkpoint_loss = tune_loss
                checkpoint = {
                    "architecture_version": ARCHITECTURE_VERSION,
                    "model_state_dict": model.state_dict(),
                    "model_spec": {
                        "hidden_dim": int(model_configuration["hidden_dim"]),
                        "gat_heads": int(model_configuration["gat_heads"]),
                        "dropout": float(model_configuration["dropout"]),
                        "use_cnn": bool(model_configuration["use_cnn"]),
                        "use_edge_attributes": bool(model_configuration["use_edge_attributes"]),
                        "fusion_mode": str(model_configuration["fusion_mode"]),
                        "use_relation_interaction": bool(model_configuration["use_relation_interaction"]),
                        "enabled_relations": list(model_configuration["enabled_relations"]),
                    },
                    "edge_dims": edge_dimensions,
                    "features": data["features"],
                    "continuous_features": data["continuous_features"],
                    "landuse_classes": data["landuse_classes"],
                    "node_scaling": data["node_scaling"],
                    "edge_scaling": data["edge_scaling"],
                    "epoch": epoch,
                    "threshold": threshold,
                    "tune_metrics": tune_metrics,
                    "metadata": {
                        "outer_fold": fold,
                        "repeat": repeat_number,
                        "sampling_seed": sampling_seed,
                        "model_seed": model_seed,
                        "checkpoint_selection": "highest tune F1",
                        "early_stopping_monitor": "tune loss",
                        "threshold_selection": "maximum tune balanced accuracy",
                        "external_labels_used": False,
                    },
                }
                torch.save(checkpoint, checkpoint_path)

        history.append(row)
        if evaluate_now and checks_without_loss_improvement >= early_stopping_checks:
            break
        if evaluate_now:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    fit_seconds = time.perf_counter() - started
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    threshold = float(checkpoint["threshold"])
    test_loss, test_labels, test_probability = predict_partition(
        model, prepared["test"], loss_function
    )
    test_metrics = compute_binary_metrics(test_labels, test_probability, threshold)
    test_metrics["loss"] = test_loss
    checkpoint["test_metrics"] = test_metrics
    checkpoint["fit_seconds"] = fit_seconds
    torch.save(checkpoint, checkpoint_path)

    selected_ids = prepared["test"]["ids"][prepared["test"]["sample_mask"].cpu().numpy()]
    pd.DataFrame(
        {
            "ID": selected_ids,
            "label": test_labels,
            "FSI": test_probability,
            "prediction_at_source_threshold": (test_probability >= threshold).astype(int),
        }
    ).to_csv(run_directory / "test_predictions.csv.gz", index=False, compression="gzip")
    pd.DataFrame(history).to_csv(run_directory / "training_history.csv", index=False)
    metrics = {
        "status": "completed",
        "outer_fold": fold,
        "repeat": repeat_number,
        "sampling_seed": sampling_seed,
        "model_seed": model_seed,
        "epochs_completed": int(history[-1]["epoch"]),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "fit_seconds": fit_seconds,
        "threshold": threshold,
        "tune_metrics": checkpoint["tune_metrics"],
        "test_metrics": test_metrics,
        "partition_sample_counts": {
            name: data["partitions"][name]["sample_counts"] for name in data["partitions"]
        },
        "cross_boundary_edges_removed": data["cross_boundary_edges_removed"],
    }
    (run_directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=True), encoding="utf-8"
    )
    return run_directory


def parse_integer_list(value: str | None, default: list[int]) -> list[int]:
    if value is None:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the paper-aligned HTGAT with fivefold spatial cross-validation"
    )
    parser.add_argument("--config", default="configs/paper_htgat.yaml")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--folds", help="Comma-separated fold IDs; default: all five")
    parser.add_argument("--repeats", help="Comma-separated repeat IDs; default: all five")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    folds = parse_integer_list(args.folds, list(config["cross_validation"]["folds"]))
    repeats_requested = set(
        parse_integer_list(
            args.repeats,
            [int(item["repeat"]) for item in config["cross_validation"]["repeats"]],
        )
    )
    repeats = [
        item
        for item in config["cross_validation"]["repeats"]
        if int(item["repeat"]) in repeats_requested
    ]
    jobs = [(fold, repeat) for fold in folds for repeat in repeats]
    if args.max_jobs is not None:
        jobs = jobs[: max(0, args.max_jobs)]
    print(f"Prepared {len(jobs)} paper-aligned training jobs")
    for fold, repeat in jobs:
        print(
            f"  fold={fold} repeat={repeat['repeat']} "
            f"sampling_seed={repeat['sampling_seed']} model_seed={repeat['model_seed']}"
        )
    if args.dry_run:
        return

    device = select_device(args.device)
    output_root = args.output_dir.resolve()
    for number, (fold, repeat) in enumerate(jobs, 1):
        destination = (
            output_root
            / f"fold_{fold}"
            / f"repeat_{repeat['repeat']}_seed_{repeat['model_seed']}"
        )
        if (destination / "metrics.json").exists():
            print(f"[{number}/{len(jobs)}] resume skip: {destination}")
            continue
        print(f"[{number}/{len(jobs)}] fold={fold} repeat={repeat['repeat']}")
        completed = train_one_job(config, fold, repeat, device, output_root)
        print(f"  completed: {completed}")


if __name__ == "__main__":
    main()
