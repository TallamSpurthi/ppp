#!/usr/bin/env python
"""Single train/test run for polymer property prediction.

Usage:
    python scripts/train.py --config configs/default.yaml --embedding chemberta --prop ea
    python scripts/train.py --embedding data/embeddings/chemberta.csv --prop ip \\
        --model RNN --dataset copolymers --data-path data/datasets
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from polymertl.data.datasets import PolymerDataset, load_dataset
from polymertl.data.embeddings import get_repeated_polymer, load_embeddings
from polymertl.data.property_map import resolve_property_name
from polymertl.models import build_model
from polymertl.training.evaluation import compute_metrics, evaluate_model
from polymertl.training.losses import build_loss_fn
from polymertl.training.schedulers import build_scheduler
from polymertl.training.trainer import train_model
from polymertl.utils.device import get_device
from polymertl.utils.seed import set_seed


def load_config(config_path: str | None) -> dict:
    """Load YAML config file, returning an empty dict if path is None."""
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="PolymerTL — Single training run")
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--model", type=str, default=None, help="RNN or MLP")
    parser.add_argument("--prop", type=str, default=None, help="Property: ip, ea, os, og")
    parser.add_argument("--embedding", type=str, default=None, help="Embedding name or path")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset type")
    parser.add_argument("--data-path", type=str, default=None, help="Path to dataset dir/file")
    parser.add_argument("--loss", type=str, default=None, help="Loss: mse, huber, l1")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate")
    parser.add_argument("--max-grad-norm", type=float, default=None, help="Gradient clipping norm")
    parser.add_argument("--checkpoint-metric", type=str, default=None, help="val_loss or val_r2")
    parser.add_argument("--warmup-epochs", type=int, default=None, help="LR warmup epochs")
    parser.add_argument(
        "--split-type",
        type=str,
        default=None,
        choices=["random", "scaffold"],
        help="Train/test split strategy: random or scaffold",
    )
    parser.add_argument(
        "--use-amp",
        type=str,
        default=None,
        choices=["true", "false", "auto"],
        help="Mixed precision training: true, false, or auto (default: auto-detect)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Merge CLI args over config (CLI takes precedence)
    model_choice = args.model or cfg.get("model", {}).get("type", "RNN")
    prop = args.prop or "ea"
    dataset_type = args.dataset or cfg.get("data", {}).get("dataset_type", "copolymers")
    data_path = args.data_path or cfg.get("data", {}).get("data_path", "data/datasets")

    train_cfg = cfg.get("training", {})
    seed = train_cfg.get("random_seed", 42)
    set_seed(seed)
    device = get_device()

    # Resolve embedding path
    embedding_input = args.embedding or "chemberta"
    embeddings_map = cfg.get("embeddings", {})
    if embedding_input in embeddings_map:
        embedding_path = embeddings_map[embedding_input]
    else:
        embedding_path = embedding_input

    # Resolve property
    prop_col = resolve_property_name(prop, dataset_type)

    # Load data
    nbits, embeddings = load_embeddings(embedding_path)
    df = load_dataset(data_path, dataset_type)
    df = df[df["property"] == prop_col]

    rep_style = cfg.get("data", {}).get("rep_style", "concat")
    repetitions = cfg.get("data", {}).get("repetitions", 100)
    nbits, X, y = get_repeated_polymer(df, embeddings, nbits, rep_style, dataset_type, repetitions)

    # Train/test split
    data_cfg = cfg.get("data", {})
    test_portion = train_cfg.get("test_portion", 0.2)
    split_type = args.split_type or data_cfg.get("split_type", "random")

    if split_type == "scaffold":
        from polymertl.data.splitting import copolymer_scaffold_split, scaffold_split

        if dataset_type == "homopolymers":
            smiles_list = df["mono"].tolist()
            train_idx, test_idx = scaffold_split(
                smiles_list, test_size=test_portion, random_seed=seed
            )
        else:
            mono_a = df["monoA"].tolist()
            mono_b = df["monoB"].tolist()
            train_idx, test_idx = copolymer_scaffold_split(
                mono_a, mono_b, test_size=test_portion, random_seed=seed
            )
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_portion, random_state=seed
        )

    batch_size = train_cfg.get("batch_size", 128)
    _pin_memory = device.type == "cuda"
    dl_kwargs = dict(num_workers=4, pin_memory=_pin_memory, persistent_workers=True)
    train_loader = DataLoader(
        PolymerDataset(X_train, y_train), batch_size=batch_size, shuffle=True, **dl_kwargs
    )
    test_loader = DataLoader(
        PolymerDataset(X_test, y_test), batch_size=batch_size, shuffle=False, **dl_kwargs
    )

    # Build model
    num_epochs = train_cfg.get("num_epochs", 100)
    lr = train_cfg.get("learning_rate", 0.001)
    patience = train_cfg.get("patience", 10)
    scheduler_name = train_cfg.get("scheduler", "CosineAnnealingLR")
    warmup_epochs = args.warmup_epochs or train_cfg.get("warmup_epochs", 0)
    max_grad_norm = args.max_grad_norm or train_cfg.get("max_grad_norm")
    checkpoint_metric = args.checkpoint_metric or train_cfg.get("checkpoint_metric", "val_loss")
    dropout_rate = args.dropout if args.dropout is not None else train_cfg.get("dropout_rate", 0.0)

    model_cfg = cfg.get("model", {})
    if model_choice.upper() == "RNN":
        rnn_cfg = model_cfg.get("rnn", {})
        model = build_model(
            "RNN",
            seq_len=repetitions,
            emb_dim=nbits,
            lstm_dim=rnn_cfg.get("lstm_dim", 128),
            linear_dim=rnn_cfg.get("linear_dim", 32),
            out_dim=1,
        ).to(device)
    elif model_choice.upper() == "MLP":
        mlp_cfg = model_cfg.get("mlp", {})
        model = build_model(
            "MLP",
            input_dim=nbits,
            hidden_dim=mlp_cfg.get("hidden_dim", 1024),
            output_dim=1,
            num_layers=mlp_cfg.get("num_layers", 9),
            dropout_rate=dropout_rate,
        ).to(device)
    elif model_choice.upper() == "ATTENTION":
        attn_cfg = model_cfg.get("attention", {})
        model = build_model(
            "Attention",
            seq_len=repetitions,
            emb_dim=nbits,
            attn_dim=attn_cfg.get("attn_dim", 64),
            hidden_dim=attn_cfg.get("hidden_dim", 128),
            dropout_rate=dropout_rate,
        ).to(device)
    elif model_choice.upper() == "TRANSFORMER":
        tf_cfg = model_cfg.get("transformer", {})
        model = build_model(
            "Transformer",
            seq_len=repetitions,
            emb_dim=nbits,
            d_model=tf_cfg.get("d_model", 128),
            nhead=tf_cfg.get("nhead", 4),
            num_encoder_layers=tf_cfg.get("num_encoder_layers", 2),
            dim_feedforward=tf_cfg.get("dim_feedforward", 256),
            hidden_dim=tf_cfg.get("hidden_dim", 128),
            dropout_rate=tf_cfg.get("dropout_rate", 0.1),
        ).to(device)
    else:
        raise ValueError(f"Unknown model: {model_choice}")

    # Compile model for optimized graph execution (PyTorch 2.0+)
    if hasattr(torch, "compile"):
        import contextlib

        with contextlib.suppress(Exception):
            model = torch.compile(model)

    loss_name = args.loss or train_cfg.get("loss", "mse")
    loss_fn = build_loss_fn(loss_name, delta=train_cfg.get("huber_delta", 1.0))
    weight_decay = train_cfg.get("weight_decay", 1e-6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_scheduler(optimizer, scheduler_name, num_epochs, warmup_epochs=warmup_epochs)

    current_time = time.strftime("%Y%m%d-%H%M%S")
    model_path = f"models/model_{model_choice}_{prop_col}_{current_time}.pt"
    os.makedirs("models", exist_ok=True)

    # Resolve use_amp
    use_amp_value = None
    if args.use_amp is not None:
        use_amp_value = {"true": True, "false": False, "auto": None}[args.use_amp]
    elif train_cfg.get("use_amp") is not None:
        use_amp_value = train_cfg["use_amp"]

    # Train
    print(f"Training {model_choice} on {prop_col} ({dataset_type}) with {embedding_input}")
    train_model(
        model,
        train_loader,
        test_loader,
        loss_fn,
        optimizer,
        scheduler,
        num_epochs=num_epochs,
        patience=patience,
        device=device,
        model_path=model_path,
        max_grad_norm=max_grad_norm,
        checkpoint_metric=checkpoint_metric,
        use_amp=use_amp_value,
    )

    # Evaluate
    predicted, targets = evaluate_model(model, test_loader, device)
    metrics = compute_metrics(predicted, targets)
    print(
        f"\nTest Results — R²: {metrics['r2']:.4f}, "
        f"MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}"
    )


if __name__ == "__main__":
    main()
