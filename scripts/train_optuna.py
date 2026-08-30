"""Optuna hyperparameter optimization script.

Runs Bayesian HPO (TPE sampler) with configurable search spaces.

Usage::

    python scripts/train_optuna.py --config configs/default.yaml \\
        --model MLP --prop ea --embedding chemberta
"""

from __future__ import annotations

import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from polymertl.data.datasets import PolymerDataset, load_dataset
from polymertl.data.embeddings import get_repeated_polymer, load_embeddings
from polymertl.data.property_map import resolve_property_name
from polymertl.integrations.optuna_hpo import create_study, default_search_space
from polymertl.models.registry import build_model
from polymertl.training.evaluation import compute_metrics, evaluate_model
from polymertl.training.losses import build_loss_fn
from polymertl.training.schedulers import build_scheduler
from polymertl.training.trainer import train_model
from polymertl.utils.device import get_device
from polymertl.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna HPO")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model", type=str, default="MLP")
    parser.add_argument("--prop", type=str, default="ea")
    parser.add_argument("--embedding", type=str, default="chemberta")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--data-path", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    optuna_cfg = config.get("optuna", {})

    dataset_type = args.dataset or data_cfg.get("dataset_type", "copolymers")
    data_path = args.data_path or data_cfg.get("data_path", "data/datasets")
    n_trials = args.n_trials or optuna_cfg.get("n_trials", 100)
    direction = optuna_cfg.get("direction", "maximize")

    device = get_device()

    # Load data
    emb_cfg = config.get("embeddings", {})
    emb_path = emb_cfg.get(args.embedding, f"data/embeddings/{args.embedding}.csv")
    result = load_embeddings(emb_path)
    if result is None:
        print(f"Failed to load embeddings from {emb_path}")
        return
    nbits, embeddings = result

    prop_col = resolve_property_name(args.prop, dataset_type)
    df = load_dataset(data_path, dataset_type, prop_col)
    if df is None:
        print("Failed to load dataset")
        return

    rep_style = data_cfg.get("rep_style", "concat")
    repetitions = 1 if rep_style == "weighted_add" else data_cfg.get("repetitions", 100)
    nbits, X, y = get_repeated_polymer(df, embeddings, nbits, rep_style, dataset_type, repetitions)

    # Split
    from sklearn.model_selection import train_test_split

    test_portion = train_cfg.get("test_portion", 0.2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_portion, random_state=train_cfg.get("random_seed", 42)
    )

    def objective(trial):
        set_seed(train_cfg.get("random_seed", 42))

        params = default_search_space(trial, args.model)

        train_loader = DataLoader(
            PolymerDataset(X_train, y_train),
            batch_size=params["batch_size"],
            shuffle=True,
        )
        test_loader = DataLoader(
            PolymerDataset(X_test, y_test),
            batch_size=params["batch_size"],
        )

        # Build model based on type
        if args.model.upper() == "MLP":
            model = build_model(
                "MLP",
                input_dim=nbits,
                hidden_dim=params.get("hidden_dim", 1024),
                output_dim=1,
                num_layers=params.get("num_layers", 9),
                dropout_rate=params.get("dropout_rate", 0.0),
            )
        elif args.model.upper() == "RNN":
            model = build_model(
                "RNN",
                seq_len=repetitions,
                emb_dim=nbits,
                lstm_dim=params.get("lstm_dim", 128),
                linear_dim=params.get("linear_dim", 32),
                out_dim=1,
            )
        else:
            return float("-inf")

        model.to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=params["learning_rate"],
            weight_decay=params["weight_decay"],
        )
        loss_fn = build_loss_fn(train_cfg.get("loss", "mse"))
        scheduler = build_scheduler(
            optimizer, params["scheduler_name"], train_cfg.get("num_epochs", 100)
        )

        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            train_model(
                model,
                train_loader,
                test_loader,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                num_epochs=train_cfg.get("num_epochs", 100),
                patience=train_cfg.get("patience", 10),
                device=device,
                model_path=tmp.name,
                show_progress=False,
            )

        predicted, targets = evaluate_model(model, test_loader, device)
        metrics = compute_metrics(predicted, targets)
        return metrics["r2"]

    study = create_study(
        direction=direction,
        study_name=f"polymertl_{args.model}_{args.prop}",
        storage=optuna_cfg.get("storage"),
    )
    study.optimize(objective, n_trials=n_trials)

    print(f"\nBest trial: {study.best_trial.value:.4f}")
    print(f"Best params: {study.best_trial.params}")


if __name__ == "__main__":
    main()
