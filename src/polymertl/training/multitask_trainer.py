"""Training loop for multi-task models.

Separate from the standard ``train_model`` because multi-task
models receive ``(x, y, selector)`` tuples from the DataLoader,
while standard models receive ``(x, y)`` tuples.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_multitask_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    num_epochs: int = 100,
    patience: int = 10,
    device: str | torch.device = "cpu",
    wandb_log: bool = False,
    model_path: str = "model.pt",
    show_progress: bool = True,
    max_grad_norm: Optional[float] = None,
) -> tuple[list[float], list[float]]:
    """Train a multi-task model with early stopping.

    The DataLoader must yield ``(x, y, selector)`` tuples where
    ``selector`` is a one-hot property indicator vector.

    Args:
        model: Multi-task model with ``forward(x, selector)`` signature.
        train_loader: DataLoader yielding ``(x, y, selector)`` tuples.
        val_loader: Validation DataLoader.
        loss_fn: Loss function.
        optimizer: Optimizer instance.
        scheduler: Optional LR scheduler.
        num_epochs: Maximum training epochs.
        patience: Early-stopping patience.
        device: Compute device.
        wandb_log: If ``True``, log to W&B.
        model_path: Path to save best checkpoint.
        show_progress: Show tqdm progress bars.
        max_grad_norm: Optional gradient clipping norm.

    Returns:
        Tuple of ``(train_losses, val_losses)``.
    """
    model.to(device)
    train_losses: list[float] = []
    val_losses: list[float] = []

    counter = 0
    best_val_loss: Optional[float] = None

    for epoch in range(num_epochs):
        # --- Training ---
        model.train()
        train_loss = 0.0
        loader = train_loader
        if show_progress:
            loader = tqdm(loader, desc=f"Training epoch {epoch + 1}/{num_epochs}")

        for x, y, selector in loader:
            x = x.to(device).float()
            y = y.to(device).float().view(-1, 1)
            selector = selector.to(device).float()

            optimizer.zero_grad()
            output = model(x, selector)
            loss = loss_fn(output, y)
            loss.backward()

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, selector in val_loader:
                x = x.to(device).float()
                y = y.to(device).float().view(-1, 1)
                selector = selector.to(device).float()

                output = model(x, selector)
                loss = loss_fn(output, y)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        # --- Logging ---
        if wandb_log:
            import wandb

            wandb.log({"train_loss": train_loss, "val_loss": val_loss})

        print(
            f"Epoch {epoch + 1}/{num_epochs}, "
            f"Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {val_loss:.4f}"
        )

        # --- LR scheduling ---
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # --- Early stopping ---
        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_path)
            counter = 0
        else:
            counter += 1
            if counter >= 5:
                print(f"Early stopping counter: {counter} out of {patience}")
            if counter >= patience:
                print("Early stopping triggered")
                break

    return train_losses, val_losses
