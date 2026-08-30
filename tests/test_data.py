"""Tests for data loading, property mapping, and dataset classes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from polymertl.data.datasets import PolymerDataset
from polymertl.data.property_map import PROPERTY_MAP, resolve_property_name


class TestPropertyMap:
    def test_resolve_ip_copolymers(self) -> None:
        assert resolve_property_name("ip", "copolymers") == "IP"

    def test_resolve_ea_homopolymers(self) -> None:
        assert resolve_property_name("ea", "homopolymers") == "Eea"

    def test_resolve_os_copolymers_2(self) -> None:
        assert resolve_property_name("os", "copolymers_2") == "oscillator_strength"

    def test_resolve_og_copolymers_2(self) -> None:
        assert resolve_property_name("og", "copolymers_2") == "optical_gap"

    def test_case_insensitive(self) -> None:
        assert resolve_property_name("IP", "copolymers") == "IP"
        assert resolve_property_name("EA", "homopolymers") == "Eea"

    def test_invalid_property_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown property"):
            resolve_property_name("nonexistent", "copolymers")

    def test_invalid_dataset_raises(self) -> None:
        with pytest.raises(ValueError, match="not available"):
            resolve_property_name("os", "copolymers")  # os only in copolymers_2

    def test_all_entries_are_strings(self) -> None:
        for prop, mapping in PROPERTY_MAP.items():
            for ds, col in mapping.items():
                assert isinstance(col, str), f"{prop}/{ds} -> {col}"


class TestPolymerDataset:
    def test_from_numpy(self) -> None:
        X = np.random.randn(10, 4, 16).astype(np.float32)
        y = np.random.randn(10).astype(np.float32)
        ds = PolymerDataset(X, y)
        assert len(ds) == 10
        x_i, y_i = ds[0]
        assert x_i.dtype == torch.float32
        assert y_i.dtype == torch.float32

    def test_from_tensor(self, random_tensor_pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        X, y = random_tensor_pair
        ds = PolymerDataset(X, y)
        assert len(ds) == 10
        x_i, y_i = ds[0]
        assert x_i.shape == (4, 16)

    def test_shapes_match(self) -> None:
        X = torch.randn(5, 3, 8)
        y = torch.randn(5)
        ds = PolymerDataset(X, y)
        x_i, y_i = ds[2]
        assert x_i.shape == (3, 8)
        assert y_i.shape == ()
