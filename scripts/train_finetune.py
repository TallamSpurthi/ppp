#!/usr/bin/env python
"""End-to-end fine-tuning of pre-trained molecular encoders.

Trains a HuggingFace ChemBERTa (or compatible) transformer directly on
SMILES strings, rather than using frozen pre-computed embeddings.  Uses
discriminative learning rates: lower LR for the pre-trained encoder,
higher LR for the randomly initialized prediction head.

Usage::

    python scripts/train_finetune.py --config configs/default.yaml --prop ea
    python scripts/train_finetune.py --prop ip --freeze-layers 4 --encoder-lr 5e-6
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from polymertl.data.datasets import load_dataset
from polymertl.data.property_map import resolve_property_name
from polymertl.data.smiles_dataset import CopolymerSMILESDataset, collate_smiles
from polymertl.models.finetunable_embedding import FineTunableChemBERTa
from polymertl.training.losses import build_loss_fn
from polymertl.utils.device import get_device
from polymertl.utils.seed import set_seed


def load_config(config_path: str | None) -> dict:
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def train_finetune(
    model: FineTunableChemBERTa,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    num_epochs: int,
    patience: int,
    device: torch.device,
    model_path: str,
) -> None:
    """Training loop adapted for SMILES-based fine-tuning."""
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        train_losses = []

        for smiles_batch, targets in train_loader:
            targets = targets.to(device)
            tokens = model.tokenize(smiles_batch, device=device)

            optimizer.zero_grad()
            preds = model(tokens["input_ids"], tokens["attention_mask"])
            loss = loss_fn(preds.squeeze(-1), targets)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        if scheduler is not None:
            scheduler.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for smiles_batch, targets in val_loader:
                targets = targets.to(device)
                tokens = model.tokenize(smiles_batch, device=device)
                preds = model(tokens["input_ids"], tokens["attention_mask"])
                loss = loss_fn(preds.squeeze(-1), targets)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)

        if epoch % 5 == 0 or epoch == num_epochs - 1:
            print(
                f"Epoch {epoch + 1:3d}/{num_epochs} — "
                f"train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # Load best model
    model.load_state_dict(torch.load(model_path, weights_only=True))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PolymerTL — Fine-tune pre-trained encoder"
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--prop", type=str, default="ea")
    parser.add_argument("--dataset", type=str, default="copolymers")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="HuggingFace model name (default: seyonec/ChemBERTa-zinc-base-v1)",
    )
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--freeze-layers", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--loss", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})
    ft_cfg = cfg.get("model", {}).get("finetune", {})

    seed = train_cfg.get("random_seed", 42)
    set_seed(seed)
    device = get_device()

    # Resolve dataset
    dataset_type = args.dataset or cfg.get("data", {}).get("dataset_type", "copolymers")
    data_path = args.data_path or cfg.get("data", {}).get("data_path", "data/datasets")
    prop_col = resolve_property_name(args.prop, dataset_type)

    df = load_dataset(data_path, dataset_type)
    df = df[df["property"] == prop_col].reset_index(drop=True)

    # Build SMILES dataset
    if dataset_type == "homopolymers":
        smiles_a = df["mono"].tolist()
        smiles_b = None
    else:
        smiles_a = df["monoA"].tolist()
        smiles_b = df["monoB"].tolist()

    targets = df["value"].values

    # Train/test split
    test_portion = train_cfg.get("test_portion", 0.2)
    indices = list(range(len(smiles_a)))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_portion, random_state=seed
    )

    train_smiles_a = [smiles_a[i] for i in train_idx]
    test_smiles_a = [smiles_a[i] for i in test_idx]
    train_smiles_b = [smiles_b[i] for i in train_idx] if smiles_b else None
    test_smiles_b = [smiles_b[i] for i in test_idx] if smiles_b else None
    train_targets = targets[train_idx]
    test_targets = targets[test_idx]

    train_ds = CopolymerSMILESDataset(train_smiles_a, train_targets, train_smiles_b)
    test_ds = CopolymerSMILESDataset(test_smiles_a, test_targets, test_smiles_b)

    batch_size = train_cfg.get("batch_size", 32)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_smiles
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_smiles
    )

    # Build model
    model_name = (
        args.model_name
        or ft_cfg.get("model_name", "seyonec/ChemBERTa-zinc-base-v1")
    )
    hidden_dim = args.hidden_dim or ft_cfg.get("hidden_dim", 256)
    dropout = args.dropout if args.dropout is not None else ft_cfg.get("dropout_rate", 0.1)
    freeze_layers = (
        args.freeze_layers
        if args.freeze_layers is not None
        else ft_cfg.get("freeze_layers", 0)
    )

    model = FineTunableChemBERTa(
        model_name=model_name,
        hidden_dim=hidden_dim,
        output_dim=1,
        dropout_rate=dropout,
        freeze_layers=freeze_layers,
    ).to(device)

    # Optimizer with discriminative LR
    encoder_lr = args.encoder_lr or ft_cfg.get("encoder_lr", 1e-5)
    head_lr = args.head_lr or ft_cfg.get("head_lr", 1e-3)
    weight_decay = train_cfg.get("weight_decay", 1e-6)
    param_groups = model.get_param_groups(encoder_lr, head_lr, weight_decay)
    optimizer = torch.optim.AdamW(param_groups)

    num_epochs = train_cfg.get("num_epochs", 50)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    loss_name = args.loss or train_cfg.get("loss", "mse")
    loss_fn = build_loss_fn(loss_name, delta=train_cfg.get("huber_delta", 1.0))

    current_time = time.strftime("%Y%m%d-%H%M%S")
    model_path = f"models/finetune_{args.prop}_{current_time}.pt"
    os.makedirs("models", exist_ok=True)

    print(f"Fine-tuning {model_name} on {prop_col} ({dataset_type})")
    print(f"  Encoder LR: {encoder_lr}, Head LR: {head_lr}")
    print(f"  Frozen layers: {freeze_layers}, Hidden dim: {hidden_dim}")
    print(f"  Train: {len(train_ds)}, Test: {len(test_ds)}")

    train_finetune(
        model,
        train_loader,
        test_loader,
        loss_fn,
        optimizer,
        scheduler,
        num_epochs=num_epochs,
        patience=train_cfg.get("patience", 10),
        device=device,
        model_path=model_path,
    )

    # Final evaluation
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for smiles_batch, targets_batch in test_loader:
            targets_batch = targets_batch.to(device)
            tokens = model.tokenize(smiles_batch, device=device)
            preds = model(tokens["input_ids"], tokens["attention_mask"])
            all_preds.append(preds.squeeze(-1).cpu().numpy())
            all_targets.append(targets_batch.cpu().numpy())

    preds_np = np.concatenate(all_preds)
    targets_np = np.concatenate(all_targets)

    from polymertl.training.evaluation import compute_metrics

    metrics = compute_metrics(preds_np, targets_np)
    print(
        f"\nTest Results — R²: {metrics['r2']:.4f}, "
        f"MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}"
    )


if __name__ == "__main__":
    main()
