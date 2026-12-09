"""Evaluation metrics, summaries, and plotting helpers."""

from src.evaluation.metrics import (
    EvaluationSummary,
    PerClassMetric,
    PredictionSample,
    compute_classification_metrics,
    compute_confusion_matrix,
    evaluate_model,
    format_classification_report,
    save_evaluation_outputs,
)
from src.evaluation.plots import (
    plot_accuracy_curve,
    plot_confusion_matrix,
    plot_loss_curve,
)

__all__ = [
    "EvaluationSummary",
    "PerClassMetric",
    "PredictionSample",
    "compute_classification_metrics",
    "compute_confusion_matrix",
    "evaluate_model",
    "format_classification_report",
    "plot_accuracy_curve",
    "plot_confusion_matrix",
    "plot_loss_curve",
    "save_evaluation_outputs",
]
