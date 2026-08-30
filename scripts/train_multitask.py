"""Multi-task training script.

Trains a shared-backbone model on multiple polymer properties
simultaneously using per-property target scaling.

Usage::

    python scripts/train_multitask.py --config configs/default.yaml --embedding chemberta
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader

from polymertl.data.datasets import load_dataset
from polymertl.data.embeddings import get_repeated_polymer, load_embeddings
from polymertl.data.multitask_dataset import MultiTaskPolymerDataset
from polymertl.data.property_map import resolve_property_name
from polymertl.models.multitask import MultiTaskModel
from polymertl.training.losses import build_loss_fn
from polymertl.training.multitask_trainer import train_multitask_model
from polymertl.training.schedulers import build_scheduler
from polymertl.utils.device import get_device
from polymertl.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-task training")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--embedding", type=str, default="chemberta")
    parser.add_argument("--dataset", type=str, default="copolymers")
    parser.add_argument("--data-path", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Extract config sections
    mtl_cfg = config.get("model", {}).get("multitask", {})
    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})

    properties = mtl_cfg.get("properties", ["ip", "ea"])
    dataset_type = args.dataset or data_cfg.get("dataset_type", "copolymers")
    data_path = args.data_path or data_cfg.get("data_path", "data/datasets")

    set_seed(train_cfg.get("random_seed", 42))
    device = get_device()

    # Load embeddings
    emb_cfg = config.get("embeddings", {})
    emb_path = emb_cfg.get(args.embedding, f"data/embeddings/{args.embedding}.csv")
    result = load_embeddings(emb_path)
    if result is None:
        print(f"Failed to load embeddings from {emb_path}")
        return
    nbits, embeddings = result

    # Load data for each property
    all_X = []
    all_y = []
    all_prop_idx = []
    scalers: dict[int, MinMaxScaler] = {}

    for prop_idx, prop_name in enumerate(properties):
        prop_col = resolve_property_name(prop_name, dataset_type)
        df = load_dataset(data_path, dataset_type, prop_col)
        if df is None or len(df) == 0:
            print(f"No data for property {prop_name}, skipping")
            continue

        rep_style = data_cfg.get("rep_style", "weighted_add")
        repetitions = 1 if rep_style == "weighted_add" else data_cfg.get("repetitions", 100)

        nbits_actual, X, y = get_repeated_polymer(
            df, embeddings, nbits, rep_style, dataset_type, repetitions
        )

        # Per-property target scaling
        scaler = MinMaxScaler()
        y_scaled = scaler.fit_transform(y.reshape(-1, 1)).ravel()
        scalers[prop_idx] = scaler

        all_X.append(X)
        all_y.append(y_scaled)
        all_prop_idx.append(np.full(len(y_scaled), prop_idx, dtype=int))

    if not all_X:
        print("No data loaded for any property")
        return

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    prop_idx_all = np.concatenate(all_prop_idx, axis=0)

    # Train/test split
    test_portion = train_cfg.get("test_portion", 0.2)
    indices = np.arange(len(X_all))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_portion, random_state=train_cfg.get("random_seed", 42)
    )

    n_properties = len(properties)
    train_dataset = MultiTaskPolymerDataset(
        X_all[train_idx], y_all[train_idx], prop_idx_all[train_idx], n_properties
    )
    test_dataset = MultiTaskPolymerDataset(
        X_all[test_idx], y_all[test_idx], prop_idx_all[test_idx], n_properties
    )

    batch_size = train_cfg.get("batch_size", 128)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # Build model
    input_dim = X_all.shape[-1]
    model = MultiTaskModel(
        input_dim=input_dim,
        n_properties=n_properties,
        hidden_dim=mtl_cfg.get("hidden_dim", 512),
        num_layers=mtl_cfg.get("num_layers", 3),
        concat_at=mtl_cfg.get("concat_at", 0),
        dropout_rate=mtl_cfg.get("dropout_rate", 0.25),
    ).to(device)

    # Build optimizer, scheduler, loss
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg.get("learning_rate", 0.001),
        weight_decay=train_cfg.get("weight_decay", 1e-6),
    )
    loss_name = train_cfg.get("loss", "mse")
    loss_fn = build_loss_fn(loss_name, delta=train_cfg.get("huber_delta", 1.0))
    scheduler = build_scheduler(
        optimizer,
        train_cfg.get("scheduler", "CosineAnnealingLR"),
        train_cfg.get("num_epochs", 100),
        warmup_epochs=train_cfg.get("warmup_epochs", 0),
    )

    # Train
    train_multitask_model(
        model,
        train_loader,
        test_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=train_cfg.get("num_epochs", 100),
        patience=train_cfg.get("patience", 10),
        device=device,
        model_path="multitask_model.pt",
        max_grad_norm=train_cfg.get("max_grad_norm"),
    )

    print("Multi-task training complete.")


if __name__ == "__main__":
    main()
