#!/usr/bin/env python
"""Generate all paper figures from experiment results.

Reads ``results/all_experiments.csv`` and produces publication-quality
figures in the ``figures/`` directory. Works with partial results —
generates whatever figures are possible from available data.

Usage::

    python scripts/generate_paper_figures.py
    python scripts/generate_paper_figures.py --results-dir results \\
        --output-dir figures --format pdf
"""

from __future__ import annotations

import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from polymertl.visualization import (
    plot_bar_comparison,
    plot_box_folds,
    plot_heatmap,
    set_publication_style,
)

matplotlib.use("Agg")  # non-interactive backend


def load_results(results_dir: str) -> pd.DataFrame:
    """Load the unified results CSV."""
    path = os.path.join(results_dir, "all_experiments.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    # Fallback: try collecting individual CSVs
    from polymertl.utils.comparison import collect_results

    return collect_results(results_dir)


def generate_comparison_figures(df: pd.DataFrame, output_dir: str, fmt: str) -> None:
    """Generate bar charts, box plots, and heatmaps per property."""
    if df.empty:
        print("No results data — skipping comparison figures.")
        return

    properties = df["prop"].unique()
    metrics = ["R2", "MAE", "RMSE"]

    for prop in properties:
        prop_df = df[df["prop"] == prop]

        for metric in metrics:
            if metric not in prop_df.columns:
                continue

            # Bar chart
            if "Model" in prop_df.columns:
                fig = plot_bar_comparison(prop_df, metric=metric, property_name=prop)
                path = os.path.join(output_dir, f"bar_{metric}_{prop}.{fmt}")
                fig.savefig(path, bbox_inches="tight")
                plt.close(fig)
                print(f"  Saved {path}")

            # Box plot
            if "Model" in prop_df.columns:
                fig = plot_box_folds(prop_df, metric=metric, property_name=prop)
                path = os.path.join(output_dir, f"box_{metric}_{prop}.{fmt}")
                fig.savefig(path, bbox_inches="tight")
                plt.close(fig)
                print(f"  Saved {path}")

            # Heatmap
            if "Model" in prop_df.columns and "Embedding" in prop_df.columns:
                fig = plot_heatmap(prop_df, metric=metric, property_name=prop)
                path = os.path.join(output_dir, f"heatmap_{metric}_{prop}.{fmt}")
                fig.savefig(path, bbox_inches="tight")
                plt.close(fig)
                print(f"  Saved {path}")


def generate_ablation_figures(results_dir: str, output_dir: str, fmt: str) -> None:
    """Generate ablation line plots from ablation_*.csv files."""
    import glob

    ablation_files = glob.glob(os.path.join(results_dir, "ablation_*.csv"))
    if not ablation_files:
        print("No ablation results — skipping ablation figures.")
        return

    set_publication_style()

    for fpath in ablation_files:
        param_name = os.path.basename(fpath).replace("ablation_", "").replace(".csv", "")
        df = pd.read_csv(fpath)

        if param_name not in df.columns:
            continue

        for metric in ["R2", "MAE", "RMSE"]:
            if metric not in df.columns:
                continue

            agg = df.groupby(param_name)[metric].agg(["mean", "std"]).reset_index()

            fig, ax = plt.subplots(figsize=(4, 3))
            ax.errorbar(
                range(len(agg)),
                agg["mean"],
                yerr=agg["std"],
                marker="o",
                capsize=4,
                linewidth=1.5,
            )
            ax.set_xticks(range(len(agg)))
            ax.set_xticklabels(agg[param_name], rotation=45, ha="right")
            ax.set_xlabel(param_name)
            ax.set_ylabel(metric)
            ax.set_title(f"Ablation: {param_name} vs {metric}")

            path = os.path.join(output_dir, f"ablation_{param_name}_{metric}.{fmt}")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved {path}")


def generate_uncertainty_figures(results_dir: str, output_dir: str, fmt: str) -> None:
    """Generate uncertainty calibration plots."""
    from polymertl.visualization import plot_uncertainty_calibration

    for fname in ["uncertainty_mc_dropout.csv", "uncertainty_ensemble.csv"]:
        fpath = os.path.join(results_dir, fname)
        if not os.path.exists(fpath):
            continue

        df = pd.read_csv(fpath)
        if not {"target", "predicted_mean", "predicted_std"}.issubset(df.columns):
            continue

        fig = plot_uncertainty_calibration(
            df["predicted_mean"].values,
            df["predicted_std"].values,
            df["target"].values,
        )
        label = fname.replace("uncertainty_", "").replace(".csv", "")
        path = os.path.join(output_dir, f"uncertainty_{label}.{fmt}")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_publication_style()

    print("Loading results...")
    df = load_results(args.results_dir)

    print(f"\nGenerating comparison figures ({len(df)} rows)...")
    generate_comparison_figures(df, args.output_dir, args.format)

    print("\nGenerating ablation figures...")
    generate_ablation_figures(args.results_dir, args.output_dir, args.format)

    print("\nGenerating uncertainty figures...")
    generate_uncertainty_figures(args.results_dir, args.output_dir, args.format)

    print(f"\nDone. Figures saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
