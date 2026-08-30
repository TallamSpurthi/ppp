"""Statistical significance tests for comparing models."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import stats


class SignificanceResult(NamedTuple):
    """Result of a statistical significance test."""

    test_name: str
    statistic: float
    p_value: float
    significant: bool  # at the given alpha


def wilcoxon_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alpha: float = 0.05,
) -> SignificanceResult:
    """Wilcoxon signed-rank test for paired samples.

    Args:
        scores_a: Per-fold scores from model A.
        scores_b: Per-fold scores from model B.
        alpha: Significance level.

    Returns:
        ``SignificanceResult`` with test name, statistic, p-value,
        and significance flag.
    """
    stat, p_value = stats.wilcoxon(scores_a, scores_b)
    return SignificanceResult("wilcoxon", float(stat), float(p_value), p_value < alpha)


def paired_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alpha: float = 0.05,
) -> SignificanceResult:
    """Paired t-test for comparing two sets of fold scores.

    Args:
        scores_a: Per-fold scores from model A.
        scores_b: Per-fold scores from model B.
        alpha: Significance level.

    Returns:
        ``SignificanceResult``.
    """
    stat, p_value = stats.ttest_rel(scores_a, scores_b)
    return SignificanceResult("paired_ttest", float(stat), float(p_value), p_value < alpha)
