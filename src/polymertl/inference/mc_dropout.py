"""Monte Carlo Dropout for uncertainty estimation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def enable_mc_dropout(model: nn.Module) -> None:
    """Enable dropout layers at inference time.

    Sets all ``nn.Dropout`` modules to training mode while keeping
    other modules in eval mode.

    Args:
        model: Model with Dropout layers.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def mc_dropout_predict(
    model: nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    n_forward_passes: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run MC Dropout inference for uncertainty estimation.

    Args:
        model: Trained model with dropout layers.
        dataloader: DataLoader for inference.
        device: Compute device.
        n_forward_passes: Number of stochastic forward passes.

    Returns:
        Tuple of ``(mean_predictions, std_predictions, all_predictions)``.

        - ``mean_predictions``: shape ``(n_samples,)``
        - ``std_predictions``: shape ``(n_samples,)``
        - ``all_predictions``: shape ``(n_forward_passes, n_samples)``
    """
    enable_mc_dropout(model)
    all_preds = []

    for _ in range(n_forward_passes):
        preds = []
        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(device).float()
                output = model(x)
                preds.append(output.cpu().numpy())
        all_preds.append(np.concatenate(preds, axis=0).ravel())

    all_preds_arr = np.array(all_preds)  # (n_forward_passes, n_samples)
    mean_preds = all_preds_arr.mean(axis=0)
    std_preds = all_preds_arr.std(axis=0)

    return mean_preds, std_preds, all_preds_arr
