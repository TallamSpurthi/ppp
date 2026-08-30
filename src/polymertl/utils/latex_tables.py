"""LaTeX table generation utilities for research papers."""

from __future__ import annotations

from typing import Optional

import pandas as pd


def _bold_best(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Bold the best value in a series using LaTeX \\textbf."""
    best = series.max() if higher_is_better else series.min()
    return series.apply(lambda x: f"\\textbf{{{x}}}" if x == best else str(x))


def results_to_latex(
    df: pd.DataFrame,
    group_by: Optional[list[str]] = None,
    metrics: Optional[list[str]] = None,
    caption: str = "",
    label: str = "",
    output_path: Optional[str] = None,
    bold_best: bool = True,
) -> str:
    """Generate a LaTeX comparison table from per-fold results.

    Aggregates metrics by ``group_by`` columns, formatting as mean +/- std.
    Uses booktabs style and optionally bolds the best value per metric.

    Args:
        df: Per-fold results DataFrame.
        group_by: Columns to group by (default: ``['Embedding', 'Model']``).
        metrics: Metrics to include (default: ``['R2', 'MAE', 'RMSE']``).
        caption: LaTeX table caption.
        label: LaTeX table label.
        output_path: If provided, write to this file.
        bold_best: If ``True``, bold the best value in each metric column.

    Returns:
        LaTeX table string.
    """
    if group_by is None:
        group_by = ["Embedding", "Model"]
    if metrics is None:
        metrics = ["R2", "MAE", "RMSE"]

    available_group = [c for c in group_by if c in df.columns]
    available_metrics = [c for c in metrics if c in df.columns]

    if not available_group or not available_metrics:
        return "% No matching columns found."

    # Aggregate
    agg = df.groupby(available_group)[available_metrics].agg(["mean", "std"])

    # Build formatted table
    rows = []
    for idx, row in agg.iterrows():
        formatted = {}
        if isinstance(idx, tuple):
            for col, val in zip(available_group, idx):
                formatted[col] = val
        else:
            formatted[available_group[0]] = idx
        for m in available_metrics:
            mean_val = row[(m, "mean")]
            std_val = row[(m, "std")]
            formatted[m] = f"{mean_val:.4f} $\\pm$ {std_val:.4f}"
        rows.append(formatted)

    result_df = pd.DataFrame(rows)

    if bold_best:
        # Extract mean values for bolding
        mean_df = agg.copy()
        for m in available_metrics:
            higher = m.upper() in ("R2", "R²")
            mean_col = mean_df[(m, "mean")]
            best_idx = mean_col.idxmax() if higher else mean_col.idxmin()
            # Bold the best row's formatted cell
            for i, (idx, _) in enumerate(agg.iterrows()):
                if idx == best_idx:
                    result_df.at[i, m] = f"\\textbf{{{result_df.at[i, m]}}}"

    # Build LaTeX
    col_spec = "l" * len(available_group) + "c" * len(available_metrics)

    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Header
    header = " & ".join(result_df.columns) + " \\\\"
    lines.append(header)
    lines.append("\\midrule")

    # Rows
    for _, row in result_df.iterrows():
        row_str = " & ".join(str(v) for v in row.values) + " \\\\"
        lines.append(row_str)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    latex = "\n".join(lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(latex)

    return latex


def significance_to_latex(
    results: list[dict],
    caption: str = "",
    label: str = "",
    output_path: Optional[str] = None,
) -> str:
    """Generate a LaTeX table from pairwise significance test results.

    Args:
        results: List of dicts with keys: ``method_a``, ``method_b``,
            ``test_name``, ``statistic``, ``p_value``, ``significant``.
        caption: LaTeX table caption.
        label: LaTeX table label.
        output_path: If provided, write to this file.

    Returns:
        LaTeX table string.
    """
    if not results:
        return "% No significance results to display."

    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\begin{tabular}{llccc}")
    lines.append("\\toprule")
    lines.append("Method A & Method B & Test & p-value & Sig. \\\\")
    lines.append("\\midrule")

    for r in results:
        p = r["p_value"]
        if p < 0.001:
            p_str = f"{p:.2e}***"
        elif p < 0.01:
            p_str = f"{p:.4f}**"
        elif p < 0.05:
            p_str = f"{p:.4f}*"
        else:
            p_str = f"{p:.4f}"
        sig_str = "Yes" if r["significant"] else "No"
        lines.append(
            f"{r['method_a']} & {r['method_b']} & {r['test_name']} & {p_str} & {sig_str} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    latex = "\n".join(lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(latex)

    return latex


def dataset_stats_to_latex(
    datasets: dict[str, dict],
    caption: str = "",
    label: str = "",
    output_path: Optional[str] = None,
) -> str:
    """Generate a dataset statistics LaTeX table.

    Args:
        datasets: Dict mapping dataset name to stats dict with keys:
            ``samples``, ``properties``, ``source``.
        caption: LaTeX table caption.
        label: LaTeX table label.
        output_path: If provided, write to this file.

    Returns:
        LaTeX table string.
    """
    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\begin{tabular}{lrll}")
    lines.append("\\toprule")
    lines.append("Dataset & Samples & Properties & Source \\\\")
    lines.append("\\midrule")

    for name, stats in datasets.items():
        props = ", ".join(stats.get("properties", []))
        source = stats.get("source", "")
        samples = stats.get("samples", 0)
        lines.append(f"{name} & {samples:,} & {props} & {source} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    latex = "\n".join(lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(latex)

    return latex


def ablation_to_latex(
    df: pd.DataFrame,
    varied_param: str,
    metric: str = "R2",
    caption: str = "",
    label: str = "",
    output_path: Optional[str] = None,
) -> str:
    """Generate an ablation study LaTeX table.

    Args:
        df: Results DataFrame with a column for ``varied_param`` and ``metric``.
        varied_param: Name of the parameter being varied.
        metric: Metric to report.
        caption: LaTeX table caption.
        label: LaTeX table label.
        output_path: If provided, write to this file.

    Returns:
        LaTeX table string.
    """
    if varied_param not in df.columns or metric not in df.columns:
        return f"% Column '{varied_param}' or '{metric}' not found."

    agg = df.groupby(varied_param)[metric].agg(["mean", "std"]).reset_index()

    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\begin{tabular}{lc}")
    lines.append("\\toprule")
    lines.append(f"{varied_param} & {metric} (mean $\\pm$ std) \\\\")
    lines.append("\\midrule")

    for _, row in agg.iterrows():
        lines.append(f"{row[varied_param]} & {row['mean']:.4f} $\\pm$ {row['std']:.4f} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    latex = "\n".join(lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(latex)

    return latex
