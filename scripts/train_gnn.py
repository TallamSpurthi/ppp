#!/usr/bin/env python
"""Train a Graph Neural Network on polymer property prediction.

Uses PyTorch Geometric's GIN (Graph Isomorphism Network) to learn
directly from molecular graphs, without pre-computed embeddings.

Usage::

    python scripts/train_gnn.py --config configs/default.yaml --prop ea
    python scripts/train_gnn.py --prop ip --hidden-dim 256 --num-layers 4

Requires: pip install torch-geometric rdkit-pypi
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split

from polymertl.data.datasets import load_dataset
from polymertl.data.graph_featurizer import (
    ATOM_FEATURE_DIM,
    copolymer_to_graph,
    smiles_to_graph,
)
from polymertl.data.property_map import resolve_property_name
from polymertl.models.gnn import GINModel
from polymertl.training.losses import build_loss_fn
from polymertl.utils.device import get_device
from polymertl.utils.seed import set_seed

try:
    from torch_geometric.loader import DataLoader as PyGDataLoader
except ImportError as e:
    raise ImportError(
        "GNN training requires torch-geometric: pip install torch-geometric"
    ) from e


def _get_frac(batch):
    """Extract copolymer fractions from a PyG batch, or None."""
    if hasattr(batch, "frac") and batch.frac is not None:
        return batch.frac.view(-1, 2)
    return None


def load_config(config_path: str | None) -> dict:
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="PolymerTL — GNN Training")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--prop", type=str, default="ea")
    parser.add_argument("--dataset", type=str, default="copolymers")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--loss", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})

    seed = train_cfg.get("random_seed", 42)
    set_seed(seed)
    device = get_device()

    # Resolve dataset
    dataset_type = args.dataset or cfg.get("data", {}).get("dataset_type", "copolymers")
    data_path = args.data_path or cfg.get("data", {}).get("data_path", "data/datasets")
    prop_col = resolve_property_name(args.prop, dataset_type)

    df = load_dataset(data_path, dataset_type)
    df = df[df["property"] == prop_col].reset_index(drop=True)

    # Convert SMILES to graphs
    print(f"Converting {len(df)} molecules to graphs...")
    graphs = []
    failed = 0
    is_copolymer = dataset_type != "homopolymers"

    for idx in range(len(df)):
        row = df.iloc[idx]
        try:
            if is_copolymer:
                frac_a = row.get("fracA", 0.5)
                frac_b = row.get("fracB", 0.5)
                graph = copolymer_to_graph(
                    row["monoA"],
                    row["monoB"],
                    frac_a=frac_a,
                    frac_b=frac_b,
                    target=row["value"],
                )
            else:
                graph = smiles_to_graph(row["mono"])
                graph.y = torch.tensor([row["value"]], dtype=torch.float)
                graph.frac = None
            graphs.append(graph)
        except (ValueError, KeyError):
            failed += 1

    print(f"  Converted: {len(graphs)}, Failed: {failed}")

    # Train/test split
    test_portion = train_cfg.get("test_portion", 0.2)
    indices = list(range(len(graphs)))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_portion, random_state=seed
    )

    train_graphs = [graphs[i] for i in train_idx]
    test_graphs = [graphs[i] for i in test_idx]

    batch_size = train_cfg.get("batch_size", 64)
    train_loader = PyGDataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader = PyGDataLoader(test_graphs, batch_size=batch_size, shuffle=False)

    # Build model
    model = GINModel(
        input_dim=ATOM_FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        output_dim=1,
        dropout_rate=args.dropout,
        use_fractions=is_copolymer,
    ).to(device)

    num_epochs = train_cfg.get("num_epochs", 100)
    lr = train_cfg.get("learning_rate", 0.001)
    weight_decay = train_cfg.get("weight_decay", 1e-6)
    patience = train_cfg.get("patience", 10)

    loss_name = args.loss or train_cfg.get("loss", "mse")
    loss_fn = build_loss_fn(loss_name, delta=train_cfg.get("huber_delta", 1.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    current_time = time.strftime("%Y%m%d-%H%M%S")
    model_path = f"models/gin_{args.prop}_{current_time}.pt"
    os.makedirs("models", exist_ok=True)

    print(f"Training GIN on {prop_col} ({dataset_type})")
    print(f"  Hidden dim: {args.hidden_dim}, Layers: {args.num_layers}")
    print(f"  Train: {len(train_graphs)}, Test: {len(test_graphs)}")

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        train_losses = []

        for batch in train_loader:
            batch = batch.to(device)
            frac = _get_frac(batch)

            optimizer.zero_grad()
            preds = model(batch.x, batch.edge_index, batch.batch, frac=frac)
            loss = loss_fn(preds.squeeze(-1), batch.y.squeeze(-1))
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                frac = _get_frac(batch)
                preds = model(batch.x, batch.edge_index, batch.batch, frac=frac)
                loss = loss_fn(preds.squeeze(-1), batch.y.squeeze(-1))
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

    # Load best model and evaluate
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            frac = _get_frac(batch)
            preds = model(batch.x, batch.edge_index, batch.batch, frac=frac)
            all_preds.append(preds.squeeze(-1).cpu().numpy())
            all_targets.append(batch.y.squeeze(-1).cpu().numpy())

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
