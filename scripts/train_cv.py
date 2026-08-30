#!/usr/bin/env python
"""K-fold cross-validation training for polymer property prediction.

Usage:
    python scripts/train_cv.py --config configs/rnn_copolymers.yaml --embedding chemberta --prop ea
    python scripts/train_cv.py --model RNN --prop ip --embedding morgan --dataset copolymers
"""

from __future__ import annotations

import argparse
import os

import yaml

from polymertl.training.cross_validation import run_kfold_cv


def load_config(config_path: str | None) -> dict:
    """Load YAML config file, returning an empty dict if path is None."""
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="PolymerTL — K-fold CV training")
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--model", type=str, default=None, help="RNN or MLP")
    parser.add_argument("--prop", type=str, default=None, help="Property: ip, ea, os, og")
    parser.add_argument("--embedding", type=str, default=None, help="Embedding name or path")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset type")
    parser.add_argument("--data-path", type=str, default=None, help="Path to dataset dir/file")
    parser.add_argument("--n-splits", type=int, default=None, help="Number of CV folds")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--loss", type=str, default=None, help="Loss: mse, huber, l1")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate")
    parser.add_argument("--max-grad-norm", type=float, default=None, help="Gradient clipping norm")
    parser.add_argument("--noise-std", type=float, default=None, help="Augmentation noise std")
    parser.add_argument("--checkpoint-metric", type=str, default=None, help="val_loss or val_r2")
    parser.add_argument("--warmup-epochs", type=int, default=None, help="LR warmup epochs")
    parser.add_argument("--stratified", action="store_true", help="Use stratified k-fold")
    parser.add_argument(
        "--feature-scaling", type=str, default=None, help="Feature scaling: standard, minmax"
    )
    parser.add_argument(
        "--target-scaling", type=str, default=None, help="Target scaling: standard, minmax"
    )
    parser.add_argument(
        "--split-type",
        type=str,
        default=None,
        choices=["random", "scaffold"],
        help="Outer train/test split strategy: random or scaffold",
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

    # Merge CLI over config
    model_choice = args.model or cfg.get("model", {}).get("type", "RNN")
    prop = args.prop or "ea"
    dataset_type = args.dataset or cfg.get("data", {}).get("dataset_type", "copolymers")
    data_path = args.data_path or cfg.get("data", {}).get("data_path", "data/datasets")

    train_cfg = cfg.get("training", {})
    cv_cfg = cfg.get("cross_validation", {})
    n_splits = args.n_splits or cv_cfg.get("n_splits", 10)

    # Resolve embedding
    embedding_input = args.embedding or "chemberta"
    embeddings_map = cfg.get("embeddings", {})
    if embedding_input in embeddings_map:
        embedding_path = embeddings_map[embedding_input]
    else:
        embedding_path = embedding_input

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    data_cfg = cfg.get("data", {})
    rnn_cfg = cfg.get("model", {}).get("rnn", {})
    mlp_cfg = cfg.get("model", {}).get("mlp", {})

    run_kfold_cv(
        model_choice=model_choice,
        prop=prop,
        dataset_type=dataset_type,
        data_path=data_path,
        embedding_path=embedding_path,
        embedding_name=embedding_input,
        n_splits=n_splits,
        num_epochs=train_cfg.get("num_epochs", 100),
        batch_size=train_cfg.get("batch_size", 128),
        learning_rate=train_cfg.get("learning_rate", 0.001),
        weight_decay=train_cfg.get("weight_decay", 1e-6),
        patience=train_cfg.get("patience", 10),
        scheduler_name=train_cfg.get("scheduler", "CosineAnnealingLR"),
        repetitions=data_cfg.get("repetitions", 100),
        rep_style=data_cfg.get("rep_style", "concat"),
        test_portion=train_cfg.get("test_portion", 0.2),
        random_seed=train_cfg.get("random_seed", 42),
        hidden_dim=mlp_cfg.get("hidden_dim", 1024),
        num_layers=mlp_cfg.get("num_layers", 9),
        lstm_dim=rnn_cfg.get("lstm_dim", 128),
        linear_dim=rnn_cfg.get("linear_dim", 32),
        wandb_log=args.wandb,
        # New params
        loss_name=args.loss or train_cfg.get("loss", "mse"),
        huber_delta=train_cfg.get("huber_delta", 1.0),
        dropout_rate=args.dropout if args.dropout is not None else mlp_cfg.get("dropout_rate", 0.0),
        max_grad_norm=args.max_grad_norm or train_cfg.get("max_grad_norm"),
        noise_std=args.noise_std if args.noise_std is not None else data_cfg.get("noise_std", 0.0),
        checkpoint_metric=(
            args.checkpoint_metric or train_cfg.get("checkpoint_metric", "val_loss")
        ),
        warmup_epochs=args.warmup_epochs or train_cfg.get("warmup_epochs", 0),
        stratified=args.stratified or cv_cfg.get("stratified", False),
        stratified_bins=cv_cfg.get("stratified_bins", 5),
        feature_scaling=(args.feature_scaling or data_cfg.get("feature_scaling")),
        target_scaling=(args.target_scaling or data_cfg.get("target_scaling")),
        model_config=cfg.get("model", {}),
        split_type=(args.split_type or data_cfg.get("split_type", "random")),
        use_amp=(
            {"true": True, "false": False, "auto": None}.get(args.use_amp)
            if args.use_amp is not None
            else train_cfg.get("use_amp")
        ),
    )


if __name__ == "__main__":
    main()
