from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_binary_metrics(
    y_true: np.ndarray, y_probability: np.ndarray, threshold: float
) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=int)
    y_probability = np.asarray(y_probability, dtype=float)
    y_predicted = (y_probability >= threshold).astype(int)

    true_positive = int(np.sum((y_true == 1) & (y_predicted == 1)))
    false_positive = int(np.sum((y_true == 0) & (y_predicted == 1)))
    false_negative = int(np.sum((y_true == 1) & (y_predicted == 0)))
    true_negative = int(np.sum((y_true == 0) & (y_predicted == 0)))

    accuracy = (true_positive + true_negative) / max(len(y_true), 1)
    precision = true_positive / max(true_positive + false_positive, 1)
    sensitivity = true_positive / max(true_positive + false_negative, 1)
    specificity = true_negative / max(true_negative + false_positive, 1)
    balanced_accuracy = 0.5 * (sensitivity + specificity)
    f1 = 2.0 * precision * sensitivity / max(precision + sensitivity, 1e-12)
    try:
        auc = float(roc_auc_score(y_true, y_probability))
    except ValueError:
        auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_true, y_probability))
    except ValueError:
        pr_auc = float("nan")

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(sensitivity),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1),
        "auc": auc,
        "pr_auc": pr_auc,
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "n_positive": int(np.sum(y_true == 1)),
        "n_negative": int(np.sum(y_true == 0)),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def select_balanced_accuracy_threshold(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    low: float = 0.10,
    high: float = 0.90,
    step: float = 0.01,
) -> float:
    """Select the source-validation threshold specified in the manuscript.

    Ties are resolved by higher F1, then by proximity to 0.5, and finally by
    the lower numerical threshold. No external labels are accepted here.
    """
    best_key: tuple[float, float, float, float] | None = None
    best_threshold = 0.5
    for value in np.arange(low, high + step / 2.0, step):
        threshold = float(round(float(value), 10))
        metrics = compute_binary_metrics(y_true, y_probability, threshold)
        key = (
            float(metrics["balanced_accuracy"]),
            float(metrics["f1"]),
            -abs(threshold - 0.5),
            -threshold,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
    return best_threshold
