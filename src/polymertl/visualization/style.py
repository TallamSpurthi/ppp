"""Publication-quality matplotlib style configuration."""

from __future__ import annotations

import matplotlib as mpl
import seaborn as sns

_STYLE_APPLIED = False


def set_publication_style() -> None:
    """Configure matplotlib and seaborn for publication-quality figures.

    Sets 300 DPI, serif fonts, appropriate sizes for single-column
    journal figures (~3.5 inches wide), and a colorblind-friendly palette.
    Calling this function multiple times is safe (no-op after first call).
    """
    global _STYLE_APPLIED  # noqa: PLW0603
    if _STYLE_APPLIED:
        return

    sns.set_theme(style="whitegrid", palette="colorblind")

    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.pad_inches": 0.05,
            "figure.figsize": (3.5, 3.0),
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "lines.linewidth": 1.5,
            "lines.markersize": 4,
        }
    )

    _STYLE_APPLIED = True


def reset_style() -> None:
    """Reset to matplotlib defaults (useful for testing)."""
    global _STYLE_APPLIED  # noqa: PLW0603
    mpl.rcdefaults()
    _STYLE_APPLIED = False
