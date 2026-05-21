from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap


TRENTO_CLASS_NAMES = [
    "Apple trees",
    "Buildings",
    "Ground",
    "Wood",
    "Vineyard",
    "Roads",
]

TRENTO_COLORS = [
    "#000000",
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#ffff33",
]


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_training_history(history: dict[str, object], output_path: str | Path) -> None:
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    epochs = np.arange(1, len(train_loss) + 1)

    output_path = _ensure_parent(output_path)
    plt.figure(figsize=(7, 4.5), dpi=150)
    plt.plot(epochs, train_loss, label="Train loss", linewidth=2)
    plt.plot(epochs, val_loss, label="Validation loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training History")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    output_path: str | Path,
    class_names: Iterable[str] = TRENTO_CLASS_NAMES,
    normalize: bool = True,
) -> None:
    cm = confusion_matrix.astype(np.float64)
    title = "Normalized Confusion Matrix" if normalize else "Confusion Matrix"
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    class_names = list(class_names)
    output_path = _ensure_parent(output_path)
    plt.figure(figsize=(7, 6), dpi=150)
    image = plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar(image, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    fmt = ".2f" if normalize else "d"
    threshold = cm.max() / 2.0 if cm.size else 0.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > threshold else "black"
            plt.text(col, row, format(cm[row, col], fmt), ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_label_map(
    label_map: np.ndarray,
    output_path: str | Path,
    class_names: Iterable[str] = TRENTO_CLASS_NAMES,
    title: str = "Trento Classification Map",
) -> None:
    class_names = ["Background", *list(class_names)]
    cmap = ListedColormap(TRENTO_COLORS[: len(class_names)])
    bounds = np.arange(-0.5, len(class_names) + 0.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)

    output_path = _ensure_parent(output_path)
    plt.figure(figsize=(10, 4.5), dpi=180)
    image = plt.imshow(label_map, cmap=cmap, norm=norm)
    plt.title(title)
    plt.axis("off")
    cbar = plt.colorbar(image, ticks=np.arange(len(class_names)), fraction=0.025, pad=0.02)
    cbar.ax.set_yticklabels(class_names)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
