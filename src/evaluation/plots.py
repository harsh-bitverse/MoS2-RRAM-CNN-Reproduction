"""Non-interactive Matplotlib plotting helpers for training and evaluation outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _save_figure(fig: Figure, output_path: str | Path, dpi: int = 150) -> Path:
    """Render and save an object-oriented Matplotlib figure without GUI side effects."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    return target


def plot_loss_curve(
    history: dict[str, list[float]],
    output_path: str | Path,
    title: str = "Training and Validation Loss",
) -> Path:
    """Plot per-epoch training and validation loss curves."""
    epochs = history.get("epoch", list(range(1, len(history.get("train_loss", [])) + 1)))
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])

    fig = Figure(figsize=(6.4, 4.2))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(epochs, train_loss, marker="o", linewidth=1.8, label="Train Loss")
    if val_loss and not all(np.isnan(val_loss)):
        ax.plot(epochs, val_loss, marker="s", linewidth=1.8, label="Validation Loss")

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_accuracy_curve(
    history: dict[str, list[float]],
    output_path: str | Path,
    title: str = "Training and Validation Accuracy",
) -> Path:
    """Plot per-epoch training and validation accuracy curves (percentage)."""
    epochs = history.get(
        "epoch", list(range(1, len(history.get("train_accuracy", [])) + 1))
    )
    train_acc = [v * 100.0 for v in history.get("train_accuracy", [])]
    val_acc = [v * 100.0 for v in history.get("val_accuracy", [])]

    fig = Figure(figsize=(6.4, 4.2))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(epochs, train_acc, marker="o", linewidth=1.8, label="Train Accuracy")
    if val_acc and not all(np.isnan(val_acc)):
        ax.plot(epochs, val_acc, marker="s", linewidth=1.8, label="Validation Accuracy")

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0.0, 102.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_confusion_matrix(
    confusion_matrix: Sequence[Sequence[int]] | np.ndarray,
    output_path: str | Path,
    class_names: Sequence[str] | None = None,
    title: str = "Test Confusion Matrix",
) -> Path:
    """Plot an annotated confusion matrix heatmap."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    n_classes = cm.shape[0]
    labels = list(class_names) if class_names is not None else [str(i) for i in range(n_classes)]

    fig = Figure(figsize=(6.5, 5.8))
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(n_classes), labels=labels)
    ax.set_yticks(range(n_classes), labels=labels)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(n_classes):
        for j in range(n_classes):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    return _save_figure(fig, output_path)
