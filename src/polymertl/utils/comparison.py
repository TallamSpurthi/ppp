"""Experiment result comparison utilities."""

from __future__ import annotations

import glob
import os
from typing import Optional

import pandas as pd


def collect_results(results_dir: str = "results") -> pd.DataFrame:
    """Collect all evaluation_metrics CSV files into a single DataFrame.

    Args:
        results_dir: Directory containing result CSVs.

    Returns:
        Combined DataFrame of all experiment results.
    """
    pattern = os.path.join(results_dir, "evaluation_metrics_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def generate_comparison_table(
    df: pd.DataFrame,
    group_by: Optional[list[str]] = None,
    metrics: Optional[list[str]] = None,
    output_path: Optional[str] = None,
) -> str:
    """Generate a comparison table from collected results.

    Args:
        df: Results DataFrame.
        group_by: Columns to group by (default: ``['Embedding', 'prop']``).
        metrics: Metrics to aggregate (default: ``['R2', 'MAE', 'RMSE']``).
        output_path: If provided, save as CSV or markdown.

    Returns:
        Markdown-formatted comparison table string.
    """
    if group_by is None:
        group_by = ["Embedding", "prop"]
    if metrics is None:
        metrics = ["R2", "MAE", "RMSE"]

    # Filter to only existing columns
    available_group = [c for c in group_by if c in df.columns]
    available_metrics = [c for c in metrics if c in df.columns]

    if not available_group or not available_metrics:
        return "No matching columns found for comparison."

    agg = df.groupby(available_group)[available_metrics].agg(["mean", "std"]).round(4)
    md = agg.to_string()

    if output_path:
        if output_path.endswith(".csv"):
            agg.to_csv(output_path)
        else:
            with open(output_path, "w") as f:
                f.write(md)

    return md
