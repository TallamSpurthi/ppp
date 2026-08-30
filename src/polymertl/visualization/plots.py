"""Plotting functions for PolymerTL paper figures."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import r2_score

from polymertl.visualization.style import set_publication_style


def plot_parity(
    predicted: np.ndarray,
    targets: np.ndarray,
    property_name: str = "",
    model_name: str = "",
    embedding_name: str = "",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Predicted vs actual scatter plot with reference line and R² annotation.

    Args:
        predicted: Predicted values.
        targets: True target values.
        property_name: Property label for the title.
        model_name: Model name for annotation.
        embedding_name: Embedding name for annotation.
        ax: Optional axes to draw on. Creates a new figure if ``None``.

    Returns:
        The matplotlib Figure.
    """
    set_publication_style()
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    r2 = r2_score(targets, predicted)

    # Scatter
    ax.scatter(targets, predicted, alpha=0.4, s=10, edgecolors="none")

    # y=x reference line
    lims = [
        min(targets.min(), predicted.min()),
        max(targets.max(), predicted.max()),
    ]
    margin = (lims[1] - lims[0]) * 0.05
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, "k--", linewidth=1, alpha=0.7)
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    # Labels
    title_parts = [p for p in [model_name, embedding_name, property_name] if p]
    title = " — ".join(title_parts) if title_parts else "Parity Plot"
    ax.set_title(title)
    ax.set_xlabel("True Value")
    ax.set_ylabel("Predicted Value")

    # R² annotation
    ax.text(
        0.05,
        0.95,
        f"R² = {r2:.4f}",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
    )

    return fig


def plot_bar_comparison(
    df: pd.DataFrame,
    metric: str = "R2",
    group_col: str = "Embedding",
    hue_col: str = "Model",
    property_name: Optional[str] = None,
) -> plt.Figure:
    """Grouped bar chart with error bars comparing metrics across groups.

    Args:
        df: Per-fold results DataFrame with columns including ``metric``,
            ``group_col``, and ``hue_col``.
        metric: Metric column name (e.g. ``'R2'``, ``'MAE'``, ``'RMSE'``).
        group_col: Column for the x-axis groups.
        hue_col: Column for the grouped bars within each x position.
        property_name: Optional property label for the title.

    Returns:
        The matplotlib Figure.
    """
    set_publication_style()
    fig, ax = plt.subplots(figsize=(7, 4))

    # Aggregate to mean and std
    agg = df.groupby([group_col, hue_col])[metric].agg(["mean", "std"]).reset_index()

    groups = agg[group_col].unique()
    hues = agg[hue_col].unique()
    n_hues = len(hues)
    x = np.arange(len(groups))
    width = 0.8 / n_hues

    colors = sns.color_palette("colorblind", n_hues)
    for i, hue in enumerate(hues):
        subset = agg[agg[hue_col] == hue]
        # Align with group order
        vals = []
        errs = []
        for g in groups:
            row = subset[subset[group_col] == g]
            vals.append(row["mean"].values[0] if len(row) else 0)
            errs.append(row["std"].values[0] if len(row) else 0)
        ax.bar(
            x + i * width - (n_hues - 1) * width / 2,
            vals,
            width,
            yerr=errs,
            label=hue,
            color=colors[i],
            capsize=3,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=0)
    ax.set_ylabel(metric)
    title = f"{metric} Comparison"
    if property_name:
        title += f" — {property_name}"
    ax.set_title(title)
    ax.legend(title=hue_col)

    return fig


def plot_box_folds(
    df: pd.DataFrame,
    metric: str = "R2",
    group_col: str = "Embedding",
    hue_col: Optional[str] = "Model",
    property_name: Optional[str] = None,
) -> plt.Figure:
    """Box plot of per-fold metric distributions with individual points overlaid.

    Args:
        df: Per-fold results DataFrame.
        metric: Metric column name.
        group_col: Column for x-axis grouping.
        hue_col: Optional hue for sub-grouping.
        property_name: Optional property label for the title.

    Returns:
        The matplotlib Figure.
    """
    set_publication_style()
    fig, ax = plt.subplots(figsize=(7, 4))

    sns.boxplot(
        data=df,
        x=group_col,
        y=metric,
        hue=hue_col,
        ax=ax,
        showfliers=False,
        linewidth=0.8,
    )
    sns.stripplot(
        data=df,
        x=group_col,
        y=metric,
        hue=hue_col,
        ax=ax,
        dodge=True,
        size=3,
        alpha=0.5,
        legend=False,
    )

    title = f"{metric} Distribution by Fold"
    if property_name:
        title += f" — {property_name}"
    ax.set_title(title)

    return fig


def plot_heatmap(
    df: pd.DataFrame,
    metric: str = "R2",
    row_col: str = "Embedding",
    col_col: str = "Model",
    property_name: Optional[str] = None,
    annot_fmt: str = ".3f",
) -> plt.Figure:
    """Annotated heatmap of metric values (embedding x model).

    Args:
        df: Per-fold results DataFrame.
        metric: Metric column name.
        row_col: Column for heatmap rows.
        col_col: Column for heatmap columns.
        property_name: Optional property label for the title.
        annot_fmt: Format string for cell annotations.

    Returns:
        The matplotlib Figure.
    """
    set_publication_style()

    # Pivot to mean values
    pivot = df.groupby([row_col, col_col])[metric].mean().unstack(col_col)

    # Choose colormap: higher-is-better (R2) vs lower-is-better (MAE, RMSE)
    cmap = "RdYlGn" if metric.upper() in ("R2", "R²") else "RdYlGn_r"

    fig, ax = plt.subplots(figsize=(5, 3.5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=annot_fmt,
        cmap=cmap,
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": metric},
    )

    title = f"{metric} Heatmap"
    if property_name:
        title += f" — {property_name}"
    ax.set_title(title)

    return fig


def plot_uncertainty_calibration(
    predicted_mean: np.ndarray,
    predicted_std: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> plt.Figure:
    """Uncertainty calibration plot: predicted std vs actual error.

    For perfectly calibrated uncertainty, predicted_std should correlate
    with the actual absolute error. This plot bins by predicted_std and
    shows the actual RMSE within each bin.

    Args:
        predicted_mean: Mean predictions from MC dropout or ensemble.
        predicted_std: Std predictions (uncertainty).
        targets: True target values.
        n_bins: Number of bins for calibration.

    Returns:
        The matplotlib Figure.
    """
    set_publication_style()
    fig, ax = plt.subplots()

    abs_errors = np.abs(predicted_mean - targets)

    # Bin by predicted std
    bin_edges = np.percentile(predicted_std, np.linspace(0, 100, n_bins + 1))
    bin_edges[-1] += 1e-10  # ensure last point is included

    bin_means_std = []
    bin_means_err = []
    for i in range(n_bins):
        mask = (predicted_std >= bin_edges[i]) & (predicted_std < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_means_std.append(predicted_std[mask].mean())
            bin_means_err.append(np.sqrt((abs_errors[mask] ** 2).mean()))

    bin_means_std = np.array(bin_means_std)
    bin_means_err = np.array(bin_means_err)

    # Plot
    ax.scatter(bin_means_std, bin_means_err, zorder=3)
    lims = [
        0,
        max(bin_means_std.max(), bin_means_err.max()) * 1.1,
    ]
    ax.plot(lims, lims, "k--", linewidth=1, alpha=0.7, label="Perfect calibration")
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    ax.set_xlabel("Predicted Uncertainty (Std)")
    ax.set_ylabel("Actual RMSE")
    ax.set_title("Uncertainty Calibration")
    ax.legend()

    return fig
