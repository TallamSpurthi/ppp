"""Ensemble prediction with multiple independently-trained models."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from polymertl.training.evaluation import evaluate_model


def ensemble_predict(
    models: list[nn.Module],
    dataloader: DataLoader,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate predictions from multiple models.

    Args:
        models: List of trained models.
        dataloader: DataLoader for inference.
        device: Compute device.

    Returns:
        Tuple of ``(mean_predictions, std_predictions, all_predictions)``.

        - ``mean_predictions``: shape ``(n_samples,)``
        - ``std_predictions``: shape ``(n_samples,)``
        - ``all_predictions``: shape ``(n_models, n_samples)``
    """
    all_preds = []
    for model in models:
        predicted, _ = evaluate_model(model, dataloader, device)
        all_preds.append(predicted.ravel())

    all_preds_arr = np.array(all_preds)
    mean_preds = all_preds_arr.mean(axis=0)
    std_preds = all_preds_arr.std(axis=0)

    return mean_preds, std_preds, all_preds_arr


def train_ensemble(
    model_factory: Callable[[], nn.Module],
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_models: int = 5,
    base_seed: int = 42,
    **train_kwargs,
) -> list[nn.Module]:
    """Train N models with different random seeds.

    Args:
        model_factory: Callable that returns a fresh model instance.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        n_models: Number of ensemble members.
        base_seed: Base seed (each model uses ``base_seed + i``).
        **train_kwargs: Arguments forwarded to ``train_model``.

    Returns:
        List of trained models.
    """
    from polymertl.training.trainer import train_model
    from polymertl.utils.seed import set_seed

    models = []
    for i in range(n_models):
        set_seed(base_seed + i)
        model = model_factory()
        train_model(model, train_loader, val_loader, **train_kwargs)
        models.append(model)

    return models
