"""Shared test fixtures for PolymerTL tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def tiny_embeddings() -> dict[str, list[float]]:
    """A small embedding dictionary with 4 fake monomers, 16-dim each."""
    return {
        "CCO": np.random.RandomState(0).randn(16).tolist(),
        "CCC": np.random.RandomState(1).randn(16).tolist(),
        "CCN": np.random.RandomState(2).randn(16).tolist(),
        "CC=O": np.random.RandomState(3).randn(16).tolist(),
    }


@pytest.fixture
def tiny_copolymer_df() -> pd.DataFrame:
    """A tiny copolymer DataFrame (10 rows) for testing."""
    rng = np.random.RandomState(42)
    monomers = ["CCO", "CCC", "CCN", "CC=O"]
    rows = []
    for _ in range(10):
        a, b = rng.choice(monomers, size=2, replace=False)
        rows.append(
            {
                "monoA": a,
                "monoB": b,
                "fracA": 0.5,
                "fracB": 0.5,
                "chain_arch": rng.choice(["alternating", "block", "random"]),
                "property": "EA",
                "value": rng.uniform(-2, 2),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def tiny_homopolymer_df() -> pd.DataFrame:
    """A tiny homopolymer DataFrame (4 rows) for testing."""
    return pd.DataFrame(
        {
            "mono": ["CCO", "CCC", "CCN", "CC=O"],
            "property": ["Eea", "Ei", "Eea", "Ei"],
            "value": [1.0, 5.5, 0.8, 6.2],
        }
    )


@pytest.fixture
def random_tensor_pair() -> tuple[torch.Tensor, torch.Tensor]:
    """Random X, y tensors for dataset tests (10 samples, seq_len=4, dim=16)."""
    X = torch.randn(10, 4, 16)
    y = torch.randn(10)
    return X, y
