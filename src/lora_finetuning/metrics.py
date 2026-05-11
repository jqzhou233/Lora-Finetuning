from __future__ import annotations

import math

import numpy as np

from .tasks import TaskSpec


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float((predictions == labels).mean())


def matthews_correlation(predictions: np.ndarray, labels: np.ndarray) -> float:
    tp = int(((predictions == 1) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())

    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0
    return float(((tp * tn) - (fp * fn)) / denominator)


def pearson_correlation(predictions: np.ndarray, labels: np.ndarray) -> float:
    predictions = predictions.astype(np.float64)
    labels = labels.astype(np.float64)

    pred_centered = predictions - predictions.mean()
    label_centered = labels - labels.mean()
    numerator = float((pred_centered * label_centered).sum())
    denominator = float(
        math.sqrt((pred_centered**2).sum()) * math.sqrt((label_centered**2).sum())
    )
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_task_metrics(task: TaskSpec, predictions: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if task.is_regression:
        primary_score = pearson_correlation(predictions, labels)
    elif task.metric_name == "matthews_correlation":
        primary_score = matthews_correlation(predictions, labels)
    else:
        primary_score = accuracy(predictions, labels)

    return {
        task.metric_name: primary_score,
        "score": primary_score,
    }
