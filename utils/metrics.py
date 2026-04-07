from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def calculate_metrics(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> dict:
    """返回 Accuracy / Precision / Recall / F1。"""
    avg_type = "binary" if num_classes == 2 else "macro"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg_type, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg_type, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg_type, zero_division=0)),
    }


def save_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    save_path: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def format_metric(value: float) -> str:
    return f"{value:.4f}"
