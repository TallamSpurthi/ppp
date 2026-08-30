"""Weights & Biases integration helpers."""

from __future__ import annotations

import logging
import os
import subprocess

logger = logging.getLogger(__name__)


def get_wandb_api_key() -> str | None:
    """Read the W&B API key from the environment."""
    return os.environ.get("WANDB_API_KEY")


def try_wandb_login() -> bool:
    """Attempt to log in to Weights & Biases.

    Returns:
        ``True`` if login succeeds, ``False`` otherwise.
    """
    api_key = get_wandb_api_key()
    if api_key:
        try:
            subprocess.run(["wandb", "login", api_key], check=True)
            return True
        except Exception as e:
            logger.warning("W&B login failed: %s", e)
            return False

    logger.warning(
        "No WANDB_API_KEY found. This run will NOT be logged to W&B. "
        "Set the WANDB_API_KEY environment variable to enable logging."
    )
    return False
