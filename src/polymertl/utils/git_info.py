"""Git metadata utilities for experiment tracking."""

from __future__ import annotations

import subprocess


def get_git_sha() -> str:
    """Return the current git commit SHA, or ``'unknown'`` if not in a git repo."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def get_git_dirty() -> bool:
    """Check if the working tree has uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "diff", "--quiet"],
            capture_output=True,
        )
        return result.returncode != 0
    except FileNotFoundError:
        return False
