#!/usr/bin/env python
"""Weights & Biases sweep for polymer property prediction.

Usage:
    python scripts/train_sweep.py --config configs/sweep.yaml
"""

from __future__ import annotations

import argparse
import os

import yaml

from polymertl.integrations.wandb_utils import try_wandb_login
from polymertl.training.cross_validation import run_kfold_cv


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="PolymerTL — W&B sweep")
    parser.add_argument("--config", type=str, required=True, help="Sweep YAML config")
    parser.add_argument(
        "--base-config",
        type=str,
        default="configs/default.yaml",
        help="Base experiment config for defaults",
    )
    args = parser.parse_args()

    sweep_cfg = load_config(args.config)

    base_cfg = {}
    if os.path.exists(args.base_config):
        base_cfg = load_config(args.base_config)

    # Login to W&B
    if not try_wandb_login():
        print("Warning: proceeding without W&B logging.")

    try:
        import wandb
    except ImportError:
        print("wandb not installed. Install with: pip install wandb")
        return

    wandb_cfg = sweep_cfg.get("wandb", {})
    project_name = wandb_cfg.get("project", "polymertl-sweep")

    # Build W&B sweep config from our YAML format
    params = sweep_cfg.get("parameters", {})
    wandb_sweep_config = {
        "name": "PolymerTL Sweep",
        "method": wandb_cfg.get("method", "grid"),
        "metric": wandb_cfg.get("metric", {"name": "test_loss", "goal": "minimize"}),
        "parameters": {k: v for k, v in params.items()},
    }

    def train_fn() -> None:
        run = wandb.init()
        config = wandb.config

        # Resolve embedding path
        embedding_name = config.get("embedding", "chemberta")
        embeddings_map = base_cfg.get("embeddings", {})
        embedding_path = embeddings_map.get(embedding_name, embedding_name)

        dataset_type = config.get("dataset_type", "copolymers")
        data_path = base_cfg.get("data", {}).get("data_path", "data/datasets")

        os.makedirs("models", exist_ok=True)
        os.makedirs("results", exist_ok=True)

        run_kfold_cv(
            model_choice=config.get("model_choice", "RNN"),
            prop=config.get("prop", "ea"),
            dataset_type=dataset_type,
            data_path=data_path,
            embedding_path=embedding_path,
            embedding_name=embedding_name,
            num_epochs=config.get("num_epochs", 200),
            batch_size=config.get("batch_size", 128),
            learning_rate=config.get("learning_rate", 0.001),
            weight_decay=config.get("weight_decay", 1e-6),
            patience=10,
            scheduler_name=config.get("scheduler", "CosineAnnealingLR"),
            repetitions=config.get("repetitions", 100),
            rep_style=config.get("rep_style", "concat"),
            test_portion=config.get("test_portion", 0.2),
            hidden_dim=config.get("hidden_dim", 1024),
            num_layers=config.get("num_layers", 9),
            lstm_dim=config.get("lstm_dim", 128),
            linear_dim=config.get("linear_dim", 32),
            wandb_log=True,
        )

        run.finish()

    sweep_id = wandb.sweep(wandb_sweep_config, project=project_name)
    wandb.agent(sweep_id, train_fn)


if __name__ == "__main__":
    main()
