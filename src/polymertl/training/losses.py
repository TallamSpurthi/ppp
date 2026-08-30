"""Loss function factory."""

from __future__ import annotations

from torch import nn


def build_loss_fn(loss_name: str, **kwargs) -> nn.Module:
    """Build a loss function by name.

    Args:
        loss_name: One of ``'mse'``, ``'huber'``, ``'l1'``.
        **kwargs: Extra arguments (e.g., ``delta`` for Huber).

    Returns:
        A PyTorch loss module.

    Raises:
        ValueError: If loss_name is not recognised.
    """
    losses = {
        "mse": lambda: nn.MSELoss(),
        "huber": lambda: nn.HuberLoss(delta=kwargs.get("delta", 1.0)),
        "l1": lambda: nn.L1Loss(),
    }
    if loss_name.lower() not in losses:
        raise ValueError(f"Unknown loss '{loss_name}'. Supported: {list(losses.keys())}")
    return losses[loss_name.lower()]()
