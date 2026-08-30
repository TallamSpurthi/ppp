"""Learning rate scheduler factory.

Replaces the duplicated if/elif scheduler construction blocks that
appeared in ``train_wandb.py`` and ``train_wandb_10cv.py``.
"""

from __future__ import annotations

from typing import Optional

import torch


class LinearWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """Linear warmup followed by a main scheduler.

    During ``warmup_epochs``, LR increases linearly from 0 to ``base_lr``.
    After warmup, delegates to the ``main_scheduler``.

    Args:
        optimizer: The optimizer.
        warmup_epochs: Number of warmup epochs.
        main_scheduler: The scheduler to use after warmup (or ``None`` for
            constant LR after warmup).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        main_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    ) -> None:
        self.warmup_epochs = warmup_epochs
        self.main_scheduler = main_scheduler
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        if self.last_epoch < self.warmup_epochs:
            alpha = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * alpha for base_lr in self.base_lrs]
        if self.main_scheduler is not None:
            return self.main_scheduler.get_last_lr()
        return self.base_lrs

    def step(self, metrics=None) -> None:
        if self.last_epoch >= self.warmup_epochs and self.main_scheduler is not None:
            if isinstance(self.main_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.main_scheduler.step(metrics)
            else:
                self.main_scheduler.step()
        super().step()


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    num_epochs: int,
    warmup_epochs: int = 0,
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Build a learning rate scheduler by name.

    Args:
        optimizer: The optimizer whose LR will be scheduled.
        scheduler_name: One of ``'StepLR'``, ``'ExponentialLR'``,
            ``'CosineAnnealingLR'``, ``'CosineAnnealingWarmRestarts'``,
            ``'ReduceLROnPlateau'``, or ``'Constant'``.
        num_epochs: Total number of training epochs (used by some schedulers).
        warmup_epochs: Number of linear warmup epochs. When > 0, the main
            scheduler is wrapped with ``LinearWarmupScheduler``.

    Returns:
        An LR scheduler instance, or ``None`` for ``'Constant'`` with no warmup.

    Raises:
        ValueError: If ``scheduler_name`` is not recognised.
    """
    builders = {
        "StepLR": lambda: torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1),
        "ExponentialLR": lambda: torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95),
        "CosineAnnealingLR": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=0
        ),
        "CosineAnnealingWarmRestarts": lambda: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(num_epochs // 4, 1), T_mult=2, eta_min=1e-6
        ),
        "ReduceLROnPlateau": lambda: torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=10
        ),
        "Constant": lambda: None,
    }

    if scheduler_name not in builders:
        raise ValueError(
            f"Unknown scheduler '{scheduler_name}'. Supported: {list(builders.keys())}"
        )

    main_scheduler = builders[scheduler_name]()

    if warmup_epochs > 0:
        return LinearWarmupScheduler(optimizer, warmup_epochs, main_scheduler)

    return main_scheduler
