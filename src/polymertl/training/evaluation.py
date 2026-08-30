"""Model evaluation utilities."""

from __future__ import annotations

import csv
import os
from typing import Any

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and collect predictions and targets.

    Args:
        model: Trained model.
        dataloader: DataLoader for the evaluation set.
        device: Compute device.

    Returns:
        Tuple of ``(predicted, targets)`` as numpy arrays.
    """
    model.eval()
    all_outputs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device).float()
            y = y.to(device).float().view(-1, 1)

            output = model(x)
            all_outputs.extend(output.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    return np.array(all_outputs), np.array(all_targets)


def compute_metrics(
    predicted: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    """Compute regression evaluation metrics.

    Args:
        predicted: Model predictions.
        targets: Ground-truth values.

    Returns:
        Dictionary with keys ``'r2'``, ``'mae'``, and ``'rmse'``.
    """
    return {
        "r2": float(r2_score(targets, predicted)),
        "mae": float(mean_absolute_error(targets, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(targets, predicted))),
    }


def log_metrics_to_csv(
    filepath: str,
    row: dict[str, Any],
    fieldnames: list[str],
) -> None:
    """Append a row of metrics to a CSV file, creating headers if needed.

    Args:
        filepath: Path to the CSV output file.
        row: Dictionary of metric values to write.
        fieldnames: Column names / header order.
    """
    write_header = not os.path.exists(filepath)
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    with open(filepath, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
