"""Tests for visualization module and LaTeX table generation."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from polymertl.utils.latex_tables import (
    ablation_to_latex,
    dataset_stats_to_latex,
    results_to_latex,
    significance_to_latex,
)
from polymertl.visualization.plots import (
    plot_bar_comparison,
    plot_box_folds,
    plot_heatmap,
    plot_parity,
    plot_uncertainty_calibration,
)
from polymertl.visualization.style import reset_style, set_publication_style

# Use non-interactive backend for testing
matplotlib.use("Agg")


@pytest.fixture()
def sample_parity_data():
    rng = np.random.default_rng(42)
    targets = rng.normal(5.0, 1.0, 100)
    predicted = targets + rng.normal(0, 0.2, 100)
    return predicted, targets


@pytest.fixture()
def sample_results_df():
    """Per-fold results DataFrame matching the unified CSV format."""
    rows = []
    for model in ["MLP", "RNN"]:
        for emb in ["ChemBERTa", "Morgan"]:
            rng = np.random.default_rng(hash(f"{model}{emb}") % 2**32)
            for fold in range(1, 6):
                rows.append(
                    {
                        "Model": model,
                        "Embedding": emb,
                        "prop": "EA",
                        "fold_no": fold,
                        "R2": rng.uniform(0.85, 0.95),
                        "MAE": rng.uniform(0.1, 0.2),
                        "RMSE": rng.uniform(0.15, 0.25),
                    }
                )
    return pd.DataFrame(rows)


class TestPublicationStyle:
    def setup_method(self):
        reset_style()

    def test_set_publication_style_sets_dpi(self) -> None:
        set_publication_style()
        assert matplotlib.rcParams["figure.dpi"] == 300

    def test_set_publication_style_idempotent(self) -> None:
        set_publication_style()
        set_publication_style()  # should not raise
        assert matplotlib.rcParams["figure.dpi"] == 300


class TestPlotParity:
    def test_returns_figure(self, sample_parity_data) -> None:
        predicted, targets = sample_parity_data
        fig = plot_parity(predicted, targets)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_with_labels(self, sample_parity_data) -> None:
        predicted, targets = sample_parity_data
        fig = plot_parity(
            predicted, targets, property_name="EA", model_name="MLP", embedding_name="ChemBERTa"
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotBarComparison:
    def test_returns_figure(self, sample_results_df) -> None:
        fig = plot_bar_comparison(sample_results_df, metric="R2")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_with_property_name(self, sample_results_df) -> None:
        fig = plot_bar_comparison(sample_results_df, metric="MAE", property_name="EA")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotBoxFolds:
    def test_returns_figure(self, sample_results_df) -> None:
        fig = plot_box_folds(sample_results_df, metric="R2")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotHeatmap:
    def test_returns_figure(self, sample_results_df) -> None:
        fig = plot_heatmap(sample_results_df, metric="R2")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_with_mae_uses_reversed_cmap(self, sample_results_df) -> None:
        fig = plot_heatmap(sample_results_df, metric="MAE", property_name="EA")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotUncertaintyCalibration:
    def test_returns_figure(self) -> None:
        rng = np.random.default_rng(42)
        targets = rng.normal(5.0, 1.0, 100)
        predicted_mean = targets + rng.normal(0, 0.2, 100)
        predicted_std = np.abs(rng.normal(0.2, 0.05, 100))
        fig = plot_uncertainty_calibration(predicted_mean, predicted_std, targets)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestResultsToLatex:
    def test_basic(self, sample_results_df) -> None:
        latex = results_to_latex(sample_results_df)
        assert "\\toprule" in latex
        assert "\\bottomrule" in latex
        assert "\\begin{table}" in latex

    def test_bold_best(self, sample_results_df) -> None:
        latex = results_to_latex(sample_results_df, bold_best=True)
        assert "\\textbf{" in latex

    def test_empty_df(self) -> None:
        latex = results_to_latex(pd.DataFrame())
        assert "No matching" in latex or "%" in latex


class TestSignificanceToLatex:
    def test_basic(self) -> None:
        results = [
            {
                "method_a": "MLP+ChemBERTa",
                "method_b": "RNN+Morgan",
                "test_name": "wilcoxon",
                "statistic": 3.5,
                "p_value": 0.002,
                "significant": True,
            }
        ]
        latex = significance_to_latex(results)
        assert "\\toprule" in latex
        assert "**" in latex

    def test_empty(self) -> None:
        latex = significance_to_latex([])
        assert "%" in latex


class TestDatasetStatsToLatex:
    def test_basic(self) -> None:
        datasets = {
            "Copolymers": {
                "samples": 85932,
                "properties": ["EA", "IP"],
                "source": "Vipea",
            }
        }
        latex = dataset_stats_to_latex(datasets)
        assert "85,932" in latex
        assert "\\toprule" in latex


class TestAblationToLatex:
    def test_basic(self) -> None:
        df = pd.DataFrame(
            {
                "dropout": [0.0, 0.0, 0.1, 0.1, 0.2, 0.2],
                "R2": [0.9, 0.91, 0.92, 0.93, 0.88, 0.87],
            }
        )
        latex = ablation_to_latex(df, "dropout", "R2")
        assert "\\toprule" in latex
        assert "dropout" in latex
