"""Training loops, evaluation, cross-validation, and LR scheduling."""

from polymertl.training.evaluation import compute_metrics, evaluate_model
from polymertl.training.schedulers import build_scheduler
from polymertl.training.trainer import train_model

__all__ = [
    "train_model",
    "evaluate_model",
    "compute_metrics",
    "build_scheduler",
]
