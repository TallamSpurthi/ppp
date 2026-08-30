#!/usr/bin/env python
"""Generate LaTeX tables for the paper.

Reads experiment results and produces booktabs-style LaTeX tables
in the ``tables/`` directory.

Usage::

    python scripts/generate_paper_tables.py
    python scripts/generate_paper_tables.py --results-dir results \\
        --output-dir tables
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

from polymertl.utils.latex_tables import (
    ablation_to_latex,
    dataset_stats_to_latex,
    results_to_latex,
    significance_to_latex,
)
from polymertl.utils.significance import wilcoxon_test


def generate_dataset_table(output_dir: str) -> None:
    """Table 1: Dataset statistics."""
    datasets = {
        "Copolymers (Vipea)": {
            "samples": 85932,
            "properties": ["EA", "IP"],
            "source": "Nagasawa et al.",
        },
        "Homopolymers (Khazana)": {
            "samples": 738,
            "properties": ["Eea", "Ei"],
            "source": "Huan et al.",
        },
        "Dataset 2 (JACS)": {
            "samples": 411,
            "properties": ["EA", "IP", "OS", "OG"],
            "source": "Aldeghi \\& Coley",
        },
    }

    latex = dataset_stats_to_latex(
        datasets,
        caption="Dataset statistics.",
        label="tab:datasets",
        output_path=os.path.join(output_dir, "dataset_stats.tex"),
    )
    print(f"  Table 1 (datasets): {len(latex)} chars")


def generate_main_results_tables(df: pd.DataFrame, output_dir: str) -> None:
    """Table 2: Main comparison tables per property."""
    if df.empty or "Model" not in df.columns:
        print("  Skipping main results (no Model column or empty data)")
        return

    for prop in sorted(df["prop"].unique()):
        prop_df = df[df["prop"] == prop]

        latex = results_to_latex(
            prop_df,
            group_by=["Embedding", "Model"],
            metrics=["R2", "MAE", "RMSE"],
            caption=f"Results for {prop} property (mean $\\pm$ std over folds).",
            label=f"tab:results_{prop}",
            output_path=os.path.join(output_dir, f"main_results_{prop}.tex"),
            bold_best=True,
        )
        print(f"  Table 2 ({prop}): {len(latex)} chars")


def generate_significance_table(df: pd.DataFrame, output_dir: str) -> None:
    """Table 3: Pairwise significance tests between top methods."""
    if df.empty or "Model" not in df.columns:
        print("  Skipping significance (no data)")
        return

    # For each property, compare top methods
    all_results = []

    for prop in sorted(df["prop"].unique()):
        prop_df = df[df["prop"] == prop]

        # Get all (Model, Embedding) combos with their per-fold R2 scores
        combos = []
        for (model, emb), group in prop_df.groupby(["Model", "Embedding"]):
            combos.append(
                {
                    "name": f"{model}+{emb}",
                    "r2_scores": group["R2"].values,
                    "mean_r2": group["R2"].mean(),
                }
            )

        # Sort by mean R2 (best first) and take top 4
        combos.sort(key=lambda x: x["mean_r2"], reverse=True)
        top = combos[:4]

        # Pairwise comparisons
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a, b = top[i], top[j]
                min_len = min(len(a["r2_scores"]), len(b["r2_scores"]))
                if min_len < 3:
                    continue

                result = wilcoxon_test(a["r2_scores"][:min_len], b["r2_scores"][:min_len])
                all_results.append(
                    {
                        "method_a": f"{a['name']} ({prop})",
                        "method_b": b["name"],
                        "test_name": result.test_name,
                        "statistic": result.statistic,
                        "p_value": result.p_value,
                        "significant": result.significant,
                    }
                )

    if all_results:
        latex = significance_to_latex(
            all_results,
            caption="Pairwise significance tests (Wilcoxon signed-rank, $\\alpha=0.05$).",
            label="tab:significance",
            output_path=os.path.join(output_dir, "significance.tex"),
        )
        print(f"  Table 3 (significance): {len(latex)} chars, {len(all_results)} comparisons")
    else:
        print("  Skipping significance (insufficient data for comparisons)")


def generate_ablation_tables(results_dir: str, output_dir: str) -> None:
    """Table 4: Ablation study results."""
    ablation_files = glob.glob(os.path.join(results_dir, "ablation_*.csv"))
    if not ablation_files:
        print("  No ablation results found")
        return

    for fpath in ablation_files:
        param_name = os.path.basename(fpath).replace("ablation_", "").replace(".csv", "")
        df = pd.read_csv(fpath)

        if param_name not in df.columns:
            continue

        latex = ablation_to_latex(
            df,
            varied_param=param_name,
            metric="R2",
            caption=f"Ablation study: effect of {param_name} on R$^2$.",
            label=f"tab:ablation_{param_name}",
            output_path=os.path.join(output_dir, f"ablation_{param_name}.tex"),
        )
        print(f"  Table 4 ({param_name}): {len(latex)} chars")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="tables")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load unified results
    unified_path = os.path.join(args.results_dir, "all_experiments.csv")
    df = pd.read_csv(unified_path) if os.path.exists(unified_path) else pd.DataFrame()

    print("Generating LaTeX tables...")
    generate_dataset_table(args.output_dir)
    generate_main_results_tables(df, args.output_dir)
    generate_significance_table(df, args.output_dir)
    generate_ablation_tables(args.results_dir, args.output_dir)

    print(f"\nDone. Tables saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
