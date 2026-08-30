#!/usr/bin/env python
"""Uncertainty quantification experiments (MC Dropout and Ensemble).

Loads a trained model checkpoint and runs MC Dropout inference, or trains
an ensemble from scratch and aggregates predictions.

Usage::

    # MC Dropout on a trained model
    python scripts/run_uncertainty.py mc-dropout \\
        --model-path models/model_MLP_ea_fold1.pt \\
        --model-type MLP --embedding chemberta --prop ea

    # Ensemble (trains 5 models from scratch)
    python scripts/run_uncertainty.py ensemble \\
        --model-type MLP --embedding chemberta --prop ea
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from polymertl.data.datasets import PolymerDataset, load_dataset
from polymertl.data.embeddings import get_repeated_polymer, load_embeddings
from polymertl.data.property_map import resolve_property_name
from polymertl.inference.ensemble import ensemble_predict, train_ensemble
from polymertl.inference.mc_dropout import enable_mc_dropout, mc_dropout_predict
from polymertl.models import build_model
from polymertl.training.evaluation import compute_metrics
from polymertl.training.losses import build_loss_fn
from polymertl.training.schedulers import build_scheduler
from polymertl.utils.device import get_device
from polymertl.utils.seed import set_seed

DEFAULT_EMBEDDING_MAP = {
    "chemberta": "data/embeddings/chemberta.csv",
    "3dinfomax": "data/embeddings/3dinfomax_dataset_2.csv",
    "unimol": "data/embeddings/unimol.csv",
    "morgan": "data/embeddings/morgan_fingerprints.csv",
}

REP_STYLE_MAP = {
    "MLP": ("weighted_add", 1),
    "RNN": ("concat", 100),
    "Attention": ("concat", 100),
    "Transformer": ("concat", 100),
}


def load_config(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def prepare_data(
    embedding_name: str,
    prop: str,
    dataset_type: str,
    rep_style: str,
    repetitions: int,
    cfg: dict,
    seed: int = 42,
) -> tuple:
    """Load data and return (X_train, X_test, y_train, y_test, nbits)."""
    embedding_map = cfg.get("embeddings", DEFAULT_EMBEDDING_MAP)
    embedding_path = embedding_map.get(embedding_name, embedding_name)
    data_path = cfg.get("data", {}).get("data_path", "data/datasets")

    nbits, embeddings = load_embeddings(embedding_path)
    df = load_dataset(data_path, dataset_type)
    prop_col = resolve_property_name(prop, dataset_type)
    df = df[df["property"] == prop_col]
    nbits, X, y = get_repeated_polymer(df, embeddings, nbits, rep_style, dataset_type, repetitions)

    test_portion = cfg.get("training", {}).get("test_portion", 0.2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_portion, random_state=seed
    )
    return X_train, X_test, y_train, y_test, nbits


def build_model_for_type(
    model_type: str, nbits: int, repetitions: int, cfg: dict, dropout_rate: float = 0.3
) -> torch.nn.Module:
    """Build model with appropriate architecture params."""
    model_cfg = cfg.get("model", {})
    if model_type.upper() == "MLP":
        mlp_cfg = model_cfg.get("mlp", {})
        return build_model(
            "MLP",
            input_dim=nbits,
            hidden_dim=mlp_cfg.get("hidden_dim", 1024),
            output_dim=1,
            num_layers=mlp_cfg.get("num_layers", 9),
            dropout_rate=dropout_rate,
        )
    elif model_type.upper() == "RNN":
        rnn_cfg = model_cfg.get("rnn", {})
        return build_model(
            "RNN",
            seq_len=repetitions,
            emb_dim=nbits,
            lstm_dim=rnn_cfg.get("lstm_dim", 128),
            linear_dim=rnn_cfg.get("linear_dim", 32),
            out_dim=1,
        )
    elif model_type.upper() == "ATTENTION":
        attn_cfg = model_cfg.get("attention", {})
        return build_model(
            "Attention",
            seq_len=repetitions,
            emb_dim=nbits,
            attn_dim=attn_cfg.get("attn_dim", 64),
            hidden_dim=attn_cfg.get("hidden_dim", 128),
            dropout_rate=dropout_rate,
        )
    elif model_type.upper() == "TRANSFORMER":
        tf_cfg = model_cfg.get("transformer", {})
        return build_model(
            "Transformer",
            seq_len=repetitions,
            emb_dim=nbits,
            d_model=tf_cfg.get("d_model", 128),
            nhead=tf_cfg.get("nhead", 4),
            num_encoder_layers=tf_cfg.get("num_encoder_layers", 2),
            dim_feedforward=tf_cfg.get("dim_feedforward", 256),
            hidden_dim=tf_cfg.get("hidden_dim", 128),
            dropout_rate=tf_cfg.get("dropout_rate", 0.1),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_mc_dropout_cmd(args) -> None:
    """Run MC Dropout uncertainty quantification."""
    cfg = load_config(args.config)
    device = get_device()
    set_seed(42)
    rep_style, repetitions = REP_STYLE_MAP.get(args.model_type, ("concat", 100))

    X_train, X_test, y_train, y_test, nbits = prepare_data(
        args.embedding, args.prop, args.dataset, rep_style, repetitions, cfg
    )
    test_loader = DataLoader(PolymerDataset(X_test, y_test), batch_size=128, shuffle=False)

    # Build and load model
    model = build_model_for_type(args.model_type, nbits, repetitions, cfg, dropout_rate=0.3)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)

    # Run MC Dropout
    enable_mc_dropout(model)
    mean_preds, std_preds, all_preds = mc_dropout_predict(
        model, test_loader, device, n_forward_passes=args.n_passes
    )

    targets = y_test if isinstance(y_test, np.ndarray) else np.array(y_test)
    metrics = compute_metrics(mean_preds, targets)

    print(f"MC Dropout Results ({args.n_passes} passes):")
    print(f"  R²: {metrics['r2']:.4f}, MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}")
    print(f"  Mean uncertainty (std): {std_preds.mean():.4f}")

    # Save results
    os.makedirs(args.results_dir, exist_ok=True)
    output_path = os.path.join(args.results_dir, "uncertainty_mc_dropout.csv")
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "predicted_mean", "predicted_std"])
        for t, m, s in zip(targets, mean_preds, std_preds):
            writer.writerow([t, m, s])
    print(f"Saved to {output_path}")


def run_ensemble_cmd(args) -> None:
    """Run ensemble uncertainty quantification."""
    cfg = load_config(args.config)
    device = get_device()
    set_seed(42)
    rep_style, repetitions = REP_STYLE_MAP.get(args.model_type, ("concat", 100))
    train_cfg = cfg.get("training", {})

    X_train, X_test, y_train, y_test, nbits = prepare_data(
        args.embedding, args.prop, args.dataset, rep_style, repetitions, cfg
    )
    train_loader = DataLoader(PolymerDataset(X_train, y_train), batch_size=128, shuffle=True)
    test_loader = DataLoader(PolymerDataset(X_test, y_test), batch_size=128, shuffle=False)

    def model_factory():
        return build_model_for_type(args.model_type, nbits, repetitions, cfg)

    loss_fn = build_loss_fn(train_cfg.get("loss", "mse"))
    scheduler_name = train_cfg.get("scheduler", "CosineAnnealingLR")
    num_epochs = train_cfg.get("num_epochs", 100)

    models = train_ensemble(
        model_factory=model_factory,
        train_loader=train_loader,
        val_loader=test_loader,
        n_models=args.n_models,
        base_seed=42,
        loss_fn=loss_fn,
        optimizer_cls=torch.optim.Adam,
        optimizer_kwargs={"lr": train_cfg.get("learning_rate", 0.001)},
        scheduler_fn=lambda opt: build_scheduler(opt, scheduler_name, num_epochs),
        num_epochs=num_epochs,
        patience=train_cfg.get("patience", 10),
        device=device,
    )

    mean_preds, std_preds, all_preds = ensemble_predict(models, test_loader, device)
    targets = y_test if isinstance(y_test, np.ndarray) else np.array(y_test)
    metrics = compute_metrics(mean_preds, targets)

    print(f"Ensemble Results ({args.n_models} models):")
    print(f"  R²: {metrics['r2']:.4f}, MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}")
    print(f"  Mean uncertainty (std): {std_preds.mean():.4f}")

    # Save results
    os.makedirs(args.results_dir, exist_ok=True)
    output_path = os.path.join(args.results_dir, "uncertainty_ensemble.csv")
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "predicted_mean", "predicted_std"])
        for t, m, s in zip(targets, mean_preds, std_preds):
            writer.writerow([t, m, s])
    print(f"Saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PolymerTL — Uncertainty Quantification")
    subparsers = parser.add_subparsers(dest="command")

    # MC Dropout subcommand
    mc = subparsers.add_parser("mc-dropout", help="MC Dropout inference")
    mc.add_argument("--model-path", required=True, help="Path to trained model .pt file")
    mc.add_argument("--model-type", required=True, help="Model type: MLP, RNN, etc.")
    mc.add_argument("--embedding", default="chemberta")
    mc.add_argument("--prop", default="ea")
    mc.add_argument("--dataset", default="copolymers")
    mc.add_argument("--config", default="configs/default.yaml")
    mc.add_argument("--n-passes", type=int, default=30)
    mc.add_argument("--results-dir", default="results")

    # Ensemble subcommand
    ens = subparsers.add_parser("ensemble", help="Train ensemble and predict")
    ens.add_argument("--model-type", required=True, help="Model type: MLP, RNN, etc.")
    ens.add_argument("--embedding", default="chemberta")
    ens.add_argument("--prop", default="ea")
    ens.add_argument("--dataset", default="copolymers")
    ens.add_argument("--config", default="configs/default.yaml")
    ens.add_argument("--n-models", type=int, default=5)
    ens.add_argument("--results-dir", default="results")

    args = parser.parse_args()

    if args.command == "mc-dropout":
        run_mc_dropout_cmd(args)
    elif args.command == "ensemble":
        run_ensemble_cmd(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
