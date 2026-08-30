#!/usr/bin/env python
"""Batch experiment runner for PolymerTL paper.

Drives the full experiment grid through ``run_kfold_cv()`` with
manifest-based resumption for interrupted runs.

Usage::

    # Full grid on copolymers
    python scripts/run_experiments.py --config configs/default.yaml

    # Specific subset
    python scripts/run_experiments.py --config configs/default.yaml \\
        --models MLP RNN --embeddings chemberta morgan --props ea ip

    # Preview grid without running
    python scripts/run_experiments.py --config configs/default.yaml --dry-run

    # Resume interrupted run
    python scripts/run_experiments.py --config configs/default.yaml --resume

    # Ablation study
    python scripts/run_experiments.py --config configs/default.yaml \\
        --ablation dropout --ablation-values 0.0 0.1 0.2 0.3 0.5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import yaml

from polymertl.training.cross_validation import run_kfold_cv

# Model → data representation mapping
# MLP uses weighted_add (2D, seq_len=1); sequence models use concat (3D, seq_len=100)
REP_STYLE_MAP = {
    "MLP": ("weighted_add", 1),
    "RNN": ("concat", 100),
    "Attention": ("concat", 100),
    "Transformer": ("concat", 100),
}

DEFAULT_EMBEDDING_MAP = {
    "chemberta": "data/embeddings/chemberta.csv",
    "3dinfomax": "data/embeddings/3dinfomax_dataset_2.csv",
    "unimol": "data/embeddings/unimol.csv",
    "morgan": "data/embeddings/morgan_fingerprints.csv",
}

DEFAULT_MODELS = ["MLP", "RNN", "Attention", "Transformer"]

DATASET_PROPS = {
    "copolymers": ["ea", "ip"],
    "copolymers_2": ["ea", "ip", "os", "og"],
}

ABLATION_DEFAULTS = {
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.5],
    "noise_std": [0.0, 0.01, 0.05, 0.1],
    "loss": ["mse", "huber", "l1"],
    "feature_scaling": ["none", "standard", "minmax"],
}

UNIFIED_CSV_FIELDNAMES = [
    "Model",
    "Embedding",
    "Dataset",
    "prop",
    "fold_no",
    "R2",
    "MAE",
    "RMSE",
]


def load_config(config_path: str) -> dict:
    """Load YAML config."""
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


def experiment_id(model: str, embedding: str, dataset: str, prop: str) -> str:
    """Generate a deterministic experiment ID."""
    return f"{model}_{embedding}_{dataset}_{prop}"


def load_manifest(manifest_path: str) -> set[str]:
    """Load completed experiment IDs from manifest."""
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            data = json.load(f)
        return set(data.get("completed", []))
    return set()


def save_manifest(manifest_path: str, completed: set[str]) -> None:
    """Save manifest with completed experiment IDs."""
    with open(manifest_path, "w") as f:
        json.dump({"completed": sorted(completed)}, f, indent=2)


def append_to_unified_csv(csv_path: str, rows: list[dict]) -> None:
    """Append rows to the unified results CSV."""
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=UNIFIED_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_single_experiment(
    model: str,
    embedding_name: str,
    embedding_path: str,
    dataset_type: str,
    prop: str,
    cfg: dict,
    results_dir: str,
    split_type: str = "random",
) -> tuple[dict, list[dict]] | tuple[None, list]:
    """Run a single experiment.

    Returns ``(results_dict, csv_rows)`` on success, or ``(None, [])`` on failure.
    CSV writing is handled by the caller for process-safety.
    """
    rep_style, repetitions = REP_STYLE_MAP.get(model, ("concat", 100))
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    cv_cfg = cfg.get("cross_validation", {})
    data_cfg = cfg.get("data", {})

    try:
        results = run_kfold_cv(
            model_choice=model,
            prop=prop,
            dataset_type=dataset_type,
            data_path=data_cfg.get("data_path", "data/datasets"),
            embedding_path=embedding_path,
            embedding_name=embedding_name,
            n_splits=cv_cfg.get("n_splits", 10),
            num_epochs=train_cfg.get("num_epochs", 100),
            batch_size=train_cfg.get("batch_size", 128),
            learning_rate=train_cfg.get("learning_rate", 0.001),
            weight_decay=train_cfg.get("weight_decay", 1e-6),
            patience=train_cfg.get("patience", 10),
            scheduler_name=train_cfg.get("scheduler", "CosineAnnealingLR"),
            repetitions=repetitions,
            rep_style=rep_style,
            test_portion=train_cfg.get("test_portion", 0.2),
            random_seed=train_cfg.get("random_seed", 42),
            hidden_dim=model_cfg.get("mlp", {}).get("hidden_dim", 1024),
            num_layers=model_cfg.get("mlp", {}).get("num_layers", 9),
            lstm_dim=model_cfg.get("rnn", {}).get("lstm_dim", 128),
            linear_dim=model_cfg.get("rnn", {}).get("linear_dim", 32),
            results_dir=results_dir,
            loss_name=train_cfg.get("loss", "mse"),
            huber_delta=train_cfg.get("huber_delta", 1.0),
            dropout_rate=model_cfg.get("mlp", {}).get("dropout_rate", 0.0),
            max_grad_norm=train_cfg.get("max_grad_norm"),
            checkpoint_metric=train_cfg.get("checkpoint_metric", "val_loss"),
            warmup_epochs=train_cfg.get("warmup_epochs", 0),
            model_config=model_cfg,
            split_type=split_type,
        )
    except Exception as e:
        print(f"FAILED: {model}/{embedding_name}/{prop} — {e}")
        return None, []

    # Build CSV rows (written by caller)
    n_folds = len(results["r2"])
    rows = [
        {
            "Model": model,
            "Embedding": embedding_name,
            "Dataset": dataset_type,
            "prop": prop,
            "fold_no": i + 1,
            "R2": results["r2"][i],
            "MAE": results["mae"][i],
            "RMSE": results["rmse"][i],
        }
        for i in range(n_folds)
    ]

    return results, rows


def run_ablation(
    cfg: dict,
    param_name: str,
    param_values: list,
    model: str,
    embedding_name: str,
    embedding_path: str,
    dataset_type: str,
    prop: str,
    results_dir: str,
) -> None:
    """Run ablation study varying one parameter."""
    ablation_csv = os.path.join(results_dir, f"ablation_{param_name}.csv")
    fieldnames = UNIFIED_CSV_FIELDNAMES + [param_name]

    rep_style, repetitions = REP_STYLE_MAP.get(model, ("concat", 100))
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    cv_cfg = cfg.get("cross_validation", {})
    data_cfg = cfg.get("data", {})

    for val in param_values:
        print(f"\n{'=' * 60}")
        print(f"Ablation: {param_name}={val}")
        print(f"{'=' * 60}")

        # Build kwargs with the varied parameter
        kwargs = {
            "model_choice": model,
            "prop": prop,
            "dataset_type": dataset_type,
            "data_path": data_cfg.get("data_path", "data/datasets"),
            "embedding_path": embedding_path,
            "embedding_name": embedding_name,
            "n_splits": cv_cfg.get("n_splits", 10),
            "num_epochs": train_cfg.get("num_epochs", 100),
            "batch_size": train_cfg.get("batch_size", 128),
            "learning_rate": train_cfg.get("learning_rate", 0.001),
            "weight_decay": train_cfg.get("weight_decay", 1e-6),
            "patience": train_cfg.get("patience", 10),
            "scheduler_name": train_cfg.get("scheduler", "CosineAnnealingLR"),
            "repetitions": repetitions,
            "rep_style": rep_style,
            "test_portion": train_cfg.get("test_portion", 0.2),
            "random_seed": train_cfg.get("random_seed", 42),
            "hidden_dim": model_cfg.get("mlp", {}).get("hidden_dim", 1024),
            "num_layers": model_cfg.get("mlp", {}).get("num_layers", 9),
            "lstm_dim": model_cfg.get("rnn", {}).get("lstm_dim", 128),
            "linear_dim": model_cfg.get("rnn", {}).get("linear_dim", 32),
            "results_dir": results_dir,
            "loss_name": train_cfg.get("loss", "mse"),
            "dropout_rate": model_cfg.get("mlp", {}).get("dropout_rate", 0.0),
            "noise_std": 0.0,
            "feature_scaling": None,
            "model_config": model_cfg,
        }

        # Override the varied parameter
        if param_name == "dropout":
            kwargs["dropout_rate"] = float(val)
        elif param_name == "noise_std":
            kwargs["noise_std"] = float(val)
        elif param_name == "loss":
            kwargs["loss_name"] = str(val)
        elif param_name == "feature_scaling":
            kwargs["feature_scaling"] = None if val == "none" else str(val)

        try:
            results = run_kfold_cv(**kwargs)
        except Exception as e:
            print(f"FAILED: ablation {param_name}={val} — {e}")
            continue

        # Write ablation results
        n_folds = len(results["r2"])
        write_header = not os.path.exists(ablation_csv)
        with open(ablation_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for i in range(n_folds):
                writer.writerow(
                    {
                        "Model": model,
                        "Embedding": embedding_name,
                        "Dataset": dataset_type,
                        "prop": prop,
                        "fold_no": i + 1,
                        "R2": results["r2"][i],
                        "MAE": results["mae"][i],
                        "RMSE": results["rmse"][i],
                        param_name: val,
                    }
                )

    print(f"\nAblation results saved to {ablation_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PolymerTL — Batch Experiment Runner")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--models", nargs="+", default=None, help="Models to run")
    parser.add_argument("--embeddings", nargs="+", default=None, help="Embeddings to use")
    parser.add_argument("--props", nargs="+", default=None, help="Properties to predict")
    parser.add_argument("--dataset", type=str, default="copolymers")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--resume", action="store_true", help="Skip completed experiments")
    parser.add_argument("--dry-run", action="store_true", help="Print grid without running")
    # Ablation
    parser.add_argument("--ablation", type=str, default=None, help="Parameter to ablate")
    parser.add_argument("--ablation-values", nargs="+", default=None)
    parser.add_argument("--ablation-model", type=str, default="MLP")
    parser.add_argument("--ablation-embedding", type=str, default="chemberta")
    parser.add_argument("--ablation-prop", type=str, default="ea")
    parser.add_argument(
        "--split-type",
        type=str,
        default=None,
        choices=["random", "scaffold"],
        help="Train/test split strategy: random or scaffold",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel experiment workers (default: 1 = sequential)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Resolve embedding map from config
    embedding_map = cfg.get("embeddings", {})
    # Remove non-path entries
    embedding_map = {k: v for k, v in embedding_map.items() if isinstance(v, str) and "/" in str(v)}
    if not embedding_map:
        embedding_map = DEFAULT_EMBEDDING_MAP

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Ablation mode
    if args.ablation:
        param_name = args.ablation
        param_values = args.ablation_values or ABLATION_DEFAULTS.get(param_name, [])
        if not param_values:
            print(f"No values for ablation parameter '{param_name}'")
            return

        emb_name = args.ablation_embedding
        emb_path = embedding_map.get(emb_name, emb_name)

        print(f"Running ablation: {param_name} = {param_values}")
        print(
            f"  Model: {args.ablation_model}, Embedding: {emb_name}, Property: {args.ablation_prop}"
        )

        run_ablation(
            cfg,
            param_name,
            param_values,
            model=args.ablation_model,
            embedding_name=emb_name,
            embedding_path=emb_path,
            dataset_type=args.dataset,
            prop=args.ablation_prop,
            results_dir=args.results_dir,
        )
        return

    # Grid mode
    models = args.models or DEFAULT_MODELS
    embeddings = args.embeddings or list(embedding_map.keys())
    props = args.props or DATASET_PROPS.get(args.dataset, ["ea", "ip"])

    # Build experiment grid
    experiments = []
    for model in models:
        for emb in embeddings:
            for prop in props:
                experiments.append(
                    {
                        "model": model,
                        "embedding": emb,
                        "prop": prop,
                        "dataset": args.dataset,
                    }
                )

    print(f"Experiment grid: {len(experiments)} configurations")
    print(f"  Models: {models}")
    print(f"  Embeddings: {embeddings}")
    print(f"  Properties: {props}")
    print(f"  Dataset: {args.dataset}")
    n_splits = cfg.get("cross_validation", {}).get("n_splits", 10)
    print(f"  Folds per config: {n_splits}")
    print(f"  Total training runs: {len(experiments) * n_splits}")

    if args.dry_run:
        print("\n--- Dry Run: Experiment List ---")
        for i, exp in enumerate(experiments, 1):
            eid = experiment_id(exp["model"], exp["embedding"], exp["dataset"], exp["prop"])
            print(f"  {i:3d}. {eid}")
        return

    # Manifest for resumption
    manifest_path = os.path.join(args.results_dir, "experiment_manifest.json")
    completed = load_manifest(manifest_path) if args.resume else set()
    unified_csv = os.path.join(args.results_dir, "all_experiments.csv")
    split_type = args.split_type or cfg.get("data", {}).get("split_type", "random")

    # Filter out already-completed experiments
    total = len(experiments)
    pending = []
    for i, exp in enumerate(experiments, 1):
        eid = experiment_id(exp["model"], exp["embedding"], exp["dataset"], exp["prop"])
        if eid in completed:
            print(f"[{i}/{total}] SKIP (already completed): {eid}")
        else:
            pending.append((i, exp, eid))

    if not pending:
        print("\nAll experiments already completed.")
        return

    n_workers = args.parallel

    if n_workers > 1:
        # Parallel execution
        print(f"\nRunning {len(pending)} experiments with {n_workers} workers")

        # Warn about GPU contention
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() < n_workers:
                print(
                    f"  WARNING: {n_workers} workers but only "
                    f"{torch.cuda.device_count()} GPU(s) — workers will share GPU memory"
                )
        except ImportError:
            pass

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_info = {}
            for i, exp, eid in pending:
                emb_path = embedding_map.get(exp["embedding"], exp["embedding"])
                future = executor.submit(
                    run_single_experiment,
                    model=exp["model"],
                    embedding_name=exp["embedding"],
                    embedding_path=emb_path,
                    dataset_type=exp["dataset"],
                    prop=exp["prop"],
                    cfg=cfg,
                    results_dir=args.results_dir,
                    split_type=split_type,
                )
                future_to_info[future] = (i, eid)

            for future in as_completed(future_to_info):
                i, eid = future_to_info[future]
                try:
                    results, rows = future.result()
                except Exception as e:
                    print(f"\n[{i}/{total}] ERROR: {eid} — {e}")
                    continue

                if results is not None:
                    append_to_unified_csv(unified_csv, rows)
                    completed.add(eid)
                    save_manifest(manifest_path, completed)
                    r2_mean = results["r2"].mean()
                    print(f"[{i}/{total}] DONE: {eid} — R² mean: {r2_mean:.4f}")
                else:
                    print(f"[{i}/{total}] FAILED: {eid}")
    else:
        # Sequential execution (default)
        for i, exp, eid in pending:
            emb_path = embedding_map.get(exp["embedding"], exp["embedding"])

            print(f"\n{'=' * 60}")
            print(f"[{i}/{total}] Running: {eid}")
            print(f"{'=' * 60}")

            start = time.time()
            results, rows = run_single_experiment(
                model=exp["model"],
                embedding_name=exp["embedding"],
                embedding_path=emb_path,
                dataset_type=exp["dataset"],
                prop=exp["prop"],
                cfg=cfg,
                results_dir=args.results_dir,
                split_type=split_type,
            )
            elapsed = time.time() - start

            if results is not None:
                append_to_unified_csv(unified_csv, rows)
                completed.add(eid)
                save_manifest(manifest_path, completed)
                r2_mean = results["r2"].mean()
                print(f"Completed in {elapsed:.1f}s — R² mean: {r2_mean:.4f}")
            else:
                print(f"Failed after {elapsed:.1f}s")

    print(f"\n{'=' * 60}")
    print(f"All experiments complete. Results: {unified_csv}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
