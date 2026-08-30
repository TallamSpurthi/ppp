"""Tests for statistical significance tests."""

from __future__ import annotations

import numpy as np

from polymertl.utils.significance import paired_ttest, wilcoxon_test


class TestWilcoxonTest:
    def test_different_distributions(self) -> None:
        a = np.array([0.8, 0.82, 0.79, 0.81, 0.83, 0.84, 0.80, 0.82, 0.85, 0.81])
        b = np.array([0.5, 0.52, 0.49, 0.51, 0.53, 0.54, 0.50, 0.52, 0.55, 0.51])
        result = wilcoxon_test(a, b)
        assert result.test_name == "wilcoxon"
        assert result.significant
        assert result.p_value < 0.05

    def test_result_fields(self) -> None:
        a = np.array([0.8, 0.82, 0.79, 0.81, 0.83])
        b = np.array([0.5, 0.52, 0.49, 0.51, 0.53])
        result = wilcoxon_test(a, b)
        assert hasattr(result, "test_name")
        assert hasattr(result, "statistic")
        assert hasattr(result, "p_value")
        assert hasattr(result, "significant")


class TestPairedTTest:
    def test_different_distributions(self) -> None:
        a = np.array([0.8, 0.82, 0.79, 0.81, 0.83, 0.84, 0.80, 0.82, 0.85, 0.81])
        b = np.array([0.5, 0.52, 0.49, 0.51, 0.53, 0.54, 0.50, 0.52, 0.55, 0.51])
        result = paired_ttest(a, b)
        assert result.test_name == "paired_ttest"
        assert result.significant
        assert result.p_value < 0.05

    def test_similar_distributions_not_significant(self) -> None:
        rng = np.random.default_rng(42)
        a = rng.normal(0.8, 0.01, 10)
        b = rng.normal(0.8, 0.01, 10)
        result = paired_ttest(a, b)
        # Similar distributions should not be significantly different
        assert result.p_value > 0.01
