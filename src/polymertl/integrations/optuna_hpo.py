"""Optuna-based hyperparameter optimization."""

from __future__ import annotations

from typing import Any, Optional


def create_study(
    direction: str = "maximize",
    study_name: Optional[str] = None,
    storage: Optional[str] = None,
):
    """Create an Optuna study.

    Args:
        direction: ``'minimize'`` or ``'maximize'``.
        study_name: Name for the study.
        storage: Database URL for persistent storage (e.g.,
            ``'sqlite:///optuna.db'``).

    Returns:
        An ``optuna.Study`` instance.
    """
    import optuna

    return optuna.create_study(
        direction=direction,
        study_name=study_name,
        storage=storage,
        sampler=optuna.samplers.TPESampler(),
    )


def default_search_space(trial, model_choice: str = "MLP") -> dict[str, Any]:
    """Define default search space for PolymerTL models.

    Args:
        trial: Optuna trial object.
        model_choice: Model type for model-specific params.

    Returns:
        Dictionary of suggested hyperparameters.
    """
    params: dict[str, Any] = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True),
        "scheduler_name": trial.suggest_categorical(
            "scheduler", ["CosineAnnealingLR", "ReduceLROnPlateau", "StepLR"]
        ),
    }

    if model_choice.upper() == "MLP":
        params["hidden_dim"] = trial.suggest_categorical("hidden_dim", [256, 512, 1024])
        params["num_layers"] = trial.suggest_int("num_layers", 3, 9)
        params["dropout_rate"] = trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.1)
    elif model_choice.upper() == "RNN":
        params["lstm_dim"] = trial.suggest_categorical("lstm_dim", [64, 128, 256])
        params["linear_dim"] = trial.suggest_categorical("linear_dim", [16, 32, 64])
    elif model_choice.upper() == "ATTENTION":
        params["attn_dim"] = trial.suggest_categorical("attn_dim", [32, 64, 128])
        params["hidden_dim"] = trial.suggest_categorical("hidden_dim", [64, 128, 256])
        params["dropout_rate"] = trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.1)
    elif model_choice.upper() == "TRANSFORMER":
        params["d_model"] = trial.suggest_categorical("d_model", [64, 128, 256])
        params["nhead"] = trial.suggest_categorical("nhead", [2, 4, 8])
        params["num_encoder_layers"] = trial.suggest_int("num_encoder_layers", 1, 4)
        params["dropout_rate"] = trial.suggest_float("dropout_rate", 0.0, 0.3, step=0.1)

    return params
