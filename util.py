from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, object]:
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    cm = confusion_matrix(y_true, y_pred)
    class_totals = cm.sum(axis=1)
    class_accuracy = np.divide(
        cm.diagonal(),
        class_totals,
        out=np.zeros_like(class_totals, dtype=np.float64),
        where=class_totals != 0,
    )
    return {
        "oa": accuracy_score(y_true, y_pred),
        "aa": float(np.mean(class_accuracy)),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "confusion_matrix": cm,
        "class_accuracy": class_accuracy,
    }


def save_checkpoint(model: torch.nn.Module, path: str | Path, extra: Dict[str, object] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model_state_dict": model.state_dict()}
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)


def load_model_state(path: str | Path, device: torch.device) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def print_metrics(metrics: Dict[str, object], elapsed_seconds: float | None = None) -> None:
    print(f"Overall Accuracy (OA): {metrics['oa']:.4f}")
    print(f"Average Accuracy (AA): {metrics['aa']:.4f}")
    print(f"Kappa Coefficient: {metrics['kappa']:.4f}")
    if elapsed_seconds is not None:
        print(f"Test time: {elapsed_seconds:.2f} seconds")
    for index, accuracy in enumerate(metrics["class_accuracy"], start=1):
        print(f"Class {index} Accuracy: {accuracy:.4f}")
