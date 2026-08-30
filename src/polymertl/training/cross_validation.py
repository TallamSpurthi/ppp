"""K-fold cross-validation runner.

Consolidates logic from ``train_10cv.py``, ``train_10cv_rnn.py``, and
``train_10cv_rnn_vipea.py`` into a single configurable function.
"""

from __future__ import annotations

import gc
import time
from typing import Optional

import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from polymertl.data.augmentation import NoisyPolymerDataset
from polymertl.data.datasets import PolymerDataset
from polymertl.data.embeddings import get_repeated_polymer, load_embeddings
from polymertl.data.property_map import resolve_property_name
from polymertl.data.scaling import fit_transform_features, inverse_transform_predictions
from polymertl.models import build_model
from polymertl.training.evaluation import compute_metrics, evaluate_model, log_metrics_to_csv
from polymertl.training.losses import build_loss_fn
from polymertl.training.schedulers import build_scheduler
from polymertl.training.trainer import train_model
from polymertl.utils.device import get_device
from polymertl.utils.seed import set_seed


def _bin_targets(y: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Bin continuous targets into discrete bins for stratified splitting.

    Uses quantile-based binning so each bin has roughly the same number of
    samples.

    Args:
        y: 1-D array of continuous target values.
        n_bins: Number of bins.

    Returns:
        Array of integer bin labels.
    """
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(y, percentiles)
    # digitize returns 1-indexed bins; clip to [0, n_bins-1]
    bins = np.digitize(y, bin_edges[1:-1])
    return bins


def run_kfold_cv(
    *,
    model_choice: str,
    prop: str,
    dataset_type: str,
    data_path: str,
    embedding_path: str,
    embedding_name: str = "",
    n_splits: int = 10,
    num_epochs: int = 100,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-6,
    patience: int = 10,
    scheduler_name: str = "CosineAnnealingLR",
    repetitions: int = 100,
    rep_style: str = "concat",
    test_portion: float = 0.2,
    random_seed: int = 42,
    # MLP-specific
    hidden_dim: int = 1024,
    num_layers: int = 9,
    # RNN-specific
    lstm_dim: int = 128,
    linear_dim: int = 32,
    # Output
    results_dir: str = "results",
    wandb_log: bool = False,
    gpu_index: int = 0,
    # New parameters (backward-compatible defaults)
    loss_name: str = "mse",
    huber_delta: float = 1.0,
    dropout_rate: float = 0.0,
    max_grad_norm: Optional[float] = None,
    noise_std: float = 0.0,
    checkpoint_metric: str = "val_loss",
    warmup_epochs: int = 0,
    stratified: bool = False,
    stratified_bins: int = 5,
    feature_scaling: Optional[str] = None,
    target_scaling: Optional[str] = None,
    model_config: Optional[dict] = None,
    split_type: str = "random",
    use_amp: Optional[bool] = None,
) -> dict[str, np.ndarray]:
    """Run k-fold cross-validation for polymer property prediction.

    Args:
        model_choice: Model name (``'RNN'``, ``'MLP'``, ``'Attention'``,
            ``'Transformer'``).
        prop: Property alias (``'ip'``, ``'ea'``, ``'os'``, ``'og'``).
        dataset_type: ``'copolymers'``, ``'homopolymers'``, or ``'copolymers_2'``.
        data_path: Path to the dataset CSV or directory.
        embedding_path: Path to the embedding CSV file.
        embedding_name: Short name for logging (e.g. ``'chemberta'``).
        n_splits: Number of CV folds.
        num_epochs: Max training epochs per fold.
        batch_size: Batch size.
        learning_rate: Initial learning rate.
        weight_decay: L2 regularisation.
        patience: Early-stopping patience.
        scheduler_name: LR scheduler name (see ``build_scheduler``).
        repetitions: Sequence length for concat representation.
        rep_style: ``'concat'`` or ``'weighted_add'``.
        test_portion: Fraction held out as the final test set.
        random_seed: Seed for reproducibility.
        hidden_dim: MLP hidden dimension.
        num_layers: MLP number of layers.
        lstm_dim: RNN LSTM hidden dimension.
        linear_dim: RNN intermediate MLP dimension.
        results_dir: Directory for CSV result files.
        wandb_log: Whether to log to Weights & Biases.
        gpu_index: GPU index for CUDA.
        loss_name: Loss function name (``'mse'``, ``'huber'``, ``'l1'``).
        huber_delta: Delta for Huber loss.
        dropout_rate: Dropout rate for models that support it.
        max_grad_norm: Gradient clipping max norm (``None`` to disable).
        noise_std: Gaussian noise std for embedding augmentation.
        checkpoint_metric: Metric for checkpointing (``'val_loss'`` or ``'val_r2'``).
        warmup_epochs: Number of LR warmup epochs.
        stratified: Use stratified k-fold with binned targets.
        stratified_bins: Number of bins for stratified splitting.
        feature_scaling: Feature scaling method (``'standard'``, ``'minmax'``, or ``None``).
        target_scaling: Target scaling method (``'standard'``, ``'minmax'``, or ``None``).
        model_config: Full model config dict from YAML (used for architecture-specific params).
        split_type: Outer train/test split strategy. ``'random'`` (default)
            or ``'scaffold'`` (Bemis-Murcko scaffold-based splitting).

    Returns:
        Dictionary with arrays of per-fold metrics: ``'r2'``, ``'mae'``, ``'rmse'``.
    """
    set_seed(random_seed)
    device = get_device(gpu_index)
    print(f"Using {device} device")

    # Resolve property name
    prop_col = resolve_property_name(prop, dataset_type)

    # Load data and embeddings
    from polymertl.data.datasets import load_dataset

    nbits_result = load_embeddings(embedding_path)
    if nbits_result is None:
        raise RuntimeError(f"Failed to load embeddings from {embedding_path}")
    nbits, embeddings = nbits_result

    df = load_dataset(data_path, dataset_type)
    if df is None:
        raise RuntimeError(f"Failed to load dataset from {data_path}")

    df = df[df["property"] == prop_col]

    print(f"Model: {model_choice} | Property: {prop_col} | Embedding: {embedding_name}")

    # Build polymer representations
    nbits, X, y = get_repeated_polymer(df, embeddings, nbits, rep_style, dataset_type, repetitions)

    # Outer train/test split
    if split_type == "scaffold":
        from polymertl.data.splitting import copolymer_scaffold_split, scaffold_split

        if dataset_type == "homopolymers":
            smiles_list = df["mono"].tolist()
            train_idx, test_idx = scaffold_split(
                smiles_list, test_size=test_portion, random_seed=random_seed
            )
        else:
            mono_a = df["monoA"].tolist()
            mono_b = df["monoB"].tolist()
            train_idx, test_idx = copolymer_scaffold_split(
                mono_a, mono_b, test_size=test_portion, random_seed=random_seed
            )
        X_temp, X_test = X[train_idx], X[test_idx]
        y_temp, y_test = y[train_idx], y[test_idx]
        print(f"Scaffold split: {len(train_idx)} train, {len(test_idx)} test")
    else:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_portion, random_state=random_seed
        )

    # Test dataloader (shared across folds)
    # Optimized DataLoader settings: multi-worker loading + pinned memory for CUDA
    _num_workers = 4
    _pin_memory = device.type == "cuda"
    dl_kwargs: dict = dict(
        num_workers=_num_workers,
        pin_memory=_pin_memory,
        persistent_workers=_num_workers > 0,
    )
    test_dataset = PolymerDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, **dl_kwargs)

    # K-fold CV — stratified or regular
    if stratified:
        y_temp_arr = y_temp if isinstance(y_temp, np.ndarray) else np.array(y_temp)
        bins = _bin_targets(y_temp_arr, n_bins=stratified_bins)
        kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
        split_iter = kfold.split(X_temp, bins)
    else:
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
        split_iter = kfold.split(X_temp, y_temp)

    # Loss function
    loss_fn = build_loss_fn(loss_name, delta=huber_delta)

    # Resolve model config
    model_config = model_config or {}

    r2s, maes, rmses = [], [], []
    current_time = time.strftime("%Y%m%d-%H%M%S")
    results_file = f"{results_dir}/evaluation_metrics_{current_time}.csv"
    summary_file = f"{results_dir}/evaluation_metrics_review_{current_time}.csv"

    for fold_no, (train_idx, val_idx) in enumerate(split_iter, start=1):
        print(f"\n--- Fold {fold_no}/{n_splits} ---")

        X_train, X_val = X_temp[train_idx], X_temp[val_idx]
        y_train = (
            y_temp[train_idx] if isinstance(y_temp, np.ndarray) else y_temp.iloc[train_idx].values
        )
        y_val = y_temp[val_idx] if isinstance(y_temp, np.ndarray) else y_temp.iloc[val_idx].values

        # Feature scaling
        target_scaler = None
        if feature_scaling is not None:
            X_train, X_val, _ = fit_transform_features(X_train, X_val, method=feature_scaling)
        if target_scaling is not None:
            from polymertl.data.scaling import build_scaler

            target_scaler = build_scaler(target_scaling)
            y_train_2d = y_train.reshape(-1, 1) if y_train.ndim == 1 else y_train
            y_train = target_scaler.fit_transform(y_train_2d).ravel()
            y_val_2d = y_val.reshape(-1, 1) if y_val.ndim == 1 else y_val
            y_val = target_scaler.transform(y_val_2d).ravel()

        train_dataset = PolymerDataset(X_train, y_train)
        val_dataset = PolymerDataset(X_val, y_val)

        # Embedding augmentation
        if noise_std > 0:
            train_dataset = NoisyPolymerDataset(train_dataset, noise_std=noise_std)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **dl_kwargs)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **dl_kwargs)

        # Build model via registry
        model_path = f"models/model_{model_choice}_{prop_col}_fold{fold_no}_{current_time}.pt"
        key = model_choice.upper()

        if key == "RNN":
            rnn_cfg = model_config.get("rnn", {})
            model = build_model(
                "RNN",
                seq_len=repetitions,
                emb_dim=nbits,
                lstm_dim=rnn_cfg.get("lstm_dim", lstm_dim),
                linear_dim=rnn_cfg.get("linear_dim", linear_dim),
                out_dim=1,
            ).to(device)
        elif key == "MLP":
            mlp_cfg = model_config.get("mlp", {})
            model = build_model(
                "MLP",
                input_dim=nbits,
                hidden_dim=mlp_cfg.get("hidden_dim", hidden_dim),
                output_dim=1,
                num_layers=mlp_cfg.get("num_layers", num_layers),
                dropout_rate=dropout_rate,
            ).to(device)
        elif key == "ATTENTION":
            attn_cfg = model_config.get("attention", {})
            model = build_model(
                "Attention",
                seq_len=repetitions,
                emb_dim=nbits,
                attn_dim=attn_cfg.get("attn_dim", 64),
                hidden_dim=attn_cfg.get("hidden_dim", 128),
                dropout_rate=dropout_rate,
            ).to(device)
        elif key == "TRANSFORMER":
            tf_cfg = model_config.get("transformer", {})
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
            raise ValueError(
                f"Unknown model: {model_choice}. Use 'RNN', 'MLP', 'Attention', or 'Transformer'."
            )

        # Compile model for optimized graph execution (PyTorch 2.0+)
        if hasattr(torch, "compile"):
            import contextlib

            with contextlib.suppress(Exception):
                model = torch.compile(model)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = build_scheduler(
            optimizer, scheduler_name, num_epochs, warmup_epochs=warmup_epochs
        )

        # Train
        train_model(
            model,
            train_loader,
            val_loader,
            loss_fn,
            optimizer,
            scheduler,
            num_epochs=num_epochs,
            patience=patience,
            device=device,
            wandb_log=wandb_log,
            model_path=model_path,
            show_progress=(key == "RNN"),
            max_grad_norm=max_grad_norm,
            checkpoint_metric=checkpoint_metric,
            use_amp=use_amp,
        )

        # Evaluate on held-out test set
        predicted, targets = evaluate_model(model, test_loader, device)

        # Inverse transform predictions if target scaling was applied
        if target_scaler is not None:
            predicted = inverse_transform_predictions(predicted, target_scaler)
            targets = inverse_transform_predictions(targets, target_scaler)

        metrics = compute_metrics(predicted, targets)

        print(
            f"Fold {fold_no} — R\u00b2: {metrics['r2']:.4f}, "
            f"MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}"
        )

        r2s.append(metrics["r2"])
        maes.append(metrics["mae"])
        rmses.append(metrics["rmse"])

        # Log to CSV
        log_metrics_to_csv(
            results_file,
            {
                "Embedding": embedding_name,
                "prop": prop_col,
                "fold_no": fold_no,
                "R2": metrics["r2"],
                "MAE": metrics["mae"],
                "RMSE": metrics["rmse"],
            },
            fieldnames=["Embedding", "prop", "fold_no", "R2", "MAE", "RMSE"],
        )

        # Clean up GPU memory
        del model, optimizer, scheduler, train_loader, val_loader
        del train_dataset, val_dataset
        torch.cuda.empty_cache()
        gc.collect()

    # Summary statistics
    results = {
        "r2": np.array(r2s),
        "mae": np.array(maes),
        "rmse": np.array(rmses),
    }

    print(f"\n{'=' * 50}")
    print(f"Results across {n_splits} folds:")
    for metric_name, values in results.items():
        print(
            f"  {metric_name.upper()}: "
            f"mean={values.mean():.4f} std={values.std():.4f} "
            f"max={values.max():.4f} min={values.min():.4f}"
        )

    # Log summary to CSV
    log_metrics_to_csv(
        summary_file,
        {
            "Embedding": embedding_name,
            "prop": prop_col,
            "R2_mean": results["r2"].mean(),
            "R2_std": results["r2"].std(),
            "R2_max": results["r2"].max(),
            "R2_min": results["r2"].min(),
            "MAE_mean": results["mae"].mean(),
            "MAE_std": results["mae"].std(),
            "MAE_max": results["mae"].max(),
            "MAE_min": results["mae"].min(),
            "RMSE_mean": results["rmse"].mean(),
            "RMSE_std": results["rmse"].std(),
            "RMSE_max": results["rmse"].max(),
            "RMSE_min": results["rmse"].min(),
        },
        fieldnames=[
            "Embedding",
            "prop",
            "R2_mean",
            "R2_std",
            "R2_max",
            "R2_min",
            "MAE_mean",
            "MAE_std",
            "MAE_max",
            "MAE_min",
            "RMSE_mean",
            "RMSE_std",
            "RMSE_max",
            "RMSE_min",
        ],
    )

    return results
