"""Classification metrics, confusion matrix, report formatting, and exports."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class PerClassMetric:
    """Precision, recall, F1, per-class accuracy, and support for one digit class."""

    label: int
    support: int
    correct: int
    accuracy: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class PredictionSample:
    """Qualitative prediction sample from test evaluation."""

    index: int
    true_label: int
    pred_label: int
    confidence: float
    correct: bool


@dataclass(frozen=True)
class EvaluationSummary:
    """Complete isolated test-set evaluation metrics and qualitative samples."""

    num_samples: int
    loss: float
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    confusion_matrix: list[list[int]]
    per_class: tuple[PerClassMetric, ...]
    prediction_samples: tuple[PredictionSample, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert evaluation summary to a JSON-serializable dictionary."""
        return {
            "num_samples": self.num_samples,
            "loss": self.loss,
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_precision": self.weighted_precision,
            "weighted_recall": self.weighted_recall,
            "weighted_f1": self.weighted_f1,
            "confusion_matrix": self.confusion_matrix,
            "per_class": [asdict(item) for item in self.per_class],
            "prediction_samples": [asdict(item) for item in self.prediction_samples],
        }


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> np.ndarray:
    """Compute a ``(num_classes, num_classes)`` confusion matrix (rows=true, cols=pred)."""
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true.shape} and y_pred {y_pred.shape}."
        )
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return matrix


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> dict[str, Any]:
    """Compute overall accuracy, confusion matrix, and per-class/macro/weighted metrics."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    total = int(cm.sum())
    overall_acc = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: list[PerClassMetric] = []
    supports = cm.sum(axis=1)
    predicted_totals = cm.sum(axis=0)

    for cls in range(num_classes):
        tp = int(cm[cls, cls])
        support = int(supports[cls])
        pred_count = int(predicted_totals[cls])

        acc = float(tp / support) if support > 0 else 0.0
        precision = float(tp / pred_count) if pred_count > 0 else 0.0
        recall = acc
        denom = precision + recall
        f1 = float((2.0 * precision * recall) / denom) if denom > 0.0 else 0.0

        per_class.append(
            PerClassMetric(
                label=cls,
                support=support,
                correct=tp,
                accuracy=acc,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )

    active = [m for m in per_class if m.support > 0]
    if active:
        macro_p = float(np.mean([m.precision for m in active]))
        macro_r = float(np.mean([m.recall for m in active]))
        macro_f1 = float(np.mean([m.f1 for m in active]))
    else:
        macro_p = macro_r = macro_f1 = 0.0

    if total > 0:
        weighted_p = float(sum(m.precision * m.support for m in per_class) / total)
        weighted_r = float(sum(m.recall * m.support for m in per_class) / total)
        weighted_f1 = float(sum(m.f1 * m.support for m in per_class) / total)
    else:
        weighted_p = weighted_r = weighted_f1 = 0.0

    return {
        "accuracy": overall_acc,
        "confusion_matrix": cm,
        "per_class": tuple(per_class),
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
    }


def format_classification_report(summary: EvaluationSummary) -> str:
    """Format a readable per-class and aggregate classification report."""
    header = (
        f"{'Class':>5} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} "
        f"{'Acc':>10} {'Support':>9}"
    )
    sep = "-" * len(header)
    lines = [
        f"Test Samples: {summary.num_samples} | Avg Loss: {summary.loss:.4f} | "
        f"Test Accuracy: {summary.accuracy * 100:.2f}%",
        sep,
        header,
        sep,
    ]
    for item in summary.per_class:
        lines.append(
            f"{item.label:>5d} {item.precision:>10.4f} {item.recall:>10.4f} "
            f"{item.f1:>10.4f} {item.accuracy * 100:>9.2f}% {item.support:>9d}"
        )
    lines.extend(
        [
            sep,
            f"{'Macro':>5} {summary.macro_precision:>10.4f} "
            f"{summary.macro_recall:>10.4f} {summary.macro_f1:>10.4f} "
            f"{'-':>10} {summary.num_samples:>9d}",
            f"{'Wtd':>5} {summary.weighted_precision:>10.4f} "
            f"{summary.weighted_recall:>10.4f} {summary.weighted_f1:>10.4f} "
            f"{summary.accuracy * 100:>9.2f}% {summary.num_samples:>9d}",
        ]
    )
    return "\n".join(lines)


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 10,
    num_prediction_samples: int = 16,
    max_batches: int | None = None,
) -> EvaluationSummary:
    """Evaluate ``model`` on the isolated test DataLoader without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    samples: list[PredictionSample] = []

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)
            probs = torch.softmax(logits, dim=1)
            confidences, preds = probs.max(dim=1)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size

            targets_np = targets.cpu().numpy()
            preds_np = preds.cpu().numpy()
            conf_np = confidences.cpu().numpy()

            all_targets.append(targets_np)
            all_preds.append(preds_np)

            for i in range(batch_size):
                if len(samples) < num_prediction_samples:
                    t_val = int(targets_np[i])
                    p_val = int(preds_np[i])
                    samples.append(
                        PredictionSample(
                            index=total_samples + i,
                            true_label=t_val,
                            pred_label=p_val,
                            confidence=float(conf_np[i]),
                            correct=(t_val == p_val),
                        )
                    )

            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader produced 0 samples.")

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)

    return EvaluationSummary(
        num_samples=total_samples,
        loss=total_loss / total_samples,
        accuracy=metrics["accuracy"],
        macro_precision=metrics["macro_precision"],
        macro_recall=metrics["macro_recall"],
        macro_f1=metrics["macro_f1"],
        weighted_precision=metrics["weighted_precision"],
        weighted_recall=metrics["weighted_recall"],
        weighted_f1=metrics["weighted_f1"],
        confusion_matrix=metrics["confusion_matrix"].tolist(),
        per_class=metrics["per_class"],
        prediction_samples=tuple(samples),
    )


def save_evaluation_outputs(
    summary: EvaluationSummary,
    history: dict[str, list[float]],
    tables_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write machine-readable JSON summary, per-class CSV, and history CSV."""
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = summary.to_dict()
    if metadata:
        summary_payload["metadata"] = metadata

    json_path = out_dir / "evaluation_summary.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    per_class_csv = out_dir / "per_class_metrics.csv"
    with open(per_class_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "support",
                "correct",
                "accuracy",
                "precision",
                "recall",
                "f1",
            ],
        )
        writer.writeheader()
        for item in summary.per_class:
            writer.writerow(asdict(item))

    history_csv = out_dir / "training_history.csv"
    keys = list(history.keys())
    num_rows = len(history[keys[0]]) if keys else 0
    with open(history_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        for row_idx in range(num_rows):
            writer.writerow([history[k][row_idx] for k in keys])

    return {
        "evaluation_summary_json": json_path,
        "per_class_metrics_csv": per_class_csv,
        "training_history_csv": history_csv,
    }
