"""Unified training loop for MLP and RNN models.

Consolidates the original ``train_MLP`` (mlp.py) and ``train_RNN``
(rnn.py) into a single function.  Both had identical structure; the
only differences were tqdm usage and some unused variable accumulation.

Bug fixes applied:
- W&B logging: originally logged ``test_loss`` as both ``train_loss``
  and ``val_loss``.  Now correctly logs ``train_loss`` and ``val_loss``.
- ``scheduler != None`` replaced with ``scheduler is not None``.

Performance improvements:
- Mixed precision training (AMP) for CUDA GPUs — 1.5–5x speedup.
- Validation R² computed from accumulated predictions to avoid redundant
  forward pass.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def _supports_amp(device: str | torch.device) -> bool:
    """Check if the device supports torch.amp autocast."""
    device_str = str(device)
    return device_str.startswith("cuda")


def train_model(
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
    checkpoint_metric: str = "val_loss",
    use_amp: Optional[bool] = None,
) -> tuple[list[float], list[float]]:
    """Train a PyTorch model with early stopping.

    Args:
        model: The neural network to train (MLP or RNN).
        train_loader: DataLoader for the training set.
        val_loader: DataLoader for the validation set.
        loss_fn: Loss function (typically ``nn.MSELoss``).
        optimizer: Optimizer instance.
        scheduler: Optional LR scheduler (or ``None`` for constant LR).
        num_epochs: Maximum number of training epochs.
        patience: Early-stopping patience (epochs without improvement).
        device: Device string or ``torch.device``.
        wandb_log: If ``True``, log losses to Weights & Biases.
        model_path: Path to save the best model checkpoint.
        show_progress: If ``True``, wrap training batches with tqdm.
        max_grad_norm: If not None, clip gradient norms to this value.
        checkpoint_metric: Metric to use for checkpointing. One of
            ``'val_loss'`` (lower is better) or ``'val_r2'`` (higher is better).
        use_amp: Enable mixed precision training. ``None`` auto-detects
            (enabled on CUDA, disabled elsewhere).

    Returns:
        Tuple of ``(train_losses, val_losses)`` — per-epoch average losses.
    """
    model.to(device)
    train_losses: list[float] = []
    val_losses: list[float] = []

    counter = 0
    best_checkpoint_value: Optional[float] = None

    # --- Mixed precision setup ---
    amp_enabled = use_amp if use_amp is not None else _supports_amp(device)
    amp_device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    scaler = torch.amp.GradScaler(device=amp_device_type, enabled=amp_enabled)
    if amp_enabled:
        print(f"Mixed precision training enabled (device: {amp_device_type})")

    for epoch in range(num_epochs):
        # --- Training ---
        model.train()
        train_loss = 0.0
        loader = train_loader
        if show_progress:
            loader = tqdm(loader, desc=f"Training epoch {epoch + 1}/{num_epochs}")

        for x, y in loader:
            x = x.to(device).float()
            y = y.to(device).float().view(-1, 1)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=amp_device_type, enabled=amp_enabled):
                output = model(x)
                loss = loss_fn(output, y)

            scaler.scale(loss).backward()

            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # --- Validation (accumulate predictions for R² if needed) ---
        model.eval()
        val_loss = 0.0
        all_preds: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device).float()
                y = y.to(device).float().view(-1, 1)

                with torch.amp.autocast(device_type=amp_device_type, enabled=amp_enabled):
                    output = model(x)
                    loss = loss_fn(output, y)

                val_loss += loss.item()

                if checkpoint_metric == "val_r2":
                    all_preds.append(output.cpu().numpy())
                    all_targets.append(y.cpu().numpy())

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        # --- Logging (BUG FIX: was logging val_loss as train_loss) ---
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

        # --- Checkpoint metric computation ---
        if checkpoint_metric == "val_r2":
            from polymertl.training.evaluation import compute_metrics

            predicted = np.concatenate(all_preds).ravel()
            targets = np.concatenate(all_targets).ravel()
            metrics = compute_metrics(predicted, targets)
            checkpoint_value = metrics["r2"]
            is_better = best_checkpoint_value is None or checkpoint_value > best_checkpoint_value
        else:
            checkpoint_value = val_loss
            is_better = best_checkpoint_value is None or checkpoint_value < best_checkpoint_value

        # --- Early stopping ---
        if is_better:
            best_checkpoint_value = checkpoint_value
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
