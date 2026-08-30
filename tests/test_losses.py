"""Tests for loss function factory."""

from __future__ import annotations

import pytest
from torch import nn

from polymertl.training.losses import build_loss_fn


class TestBuildLossFn:
    def test_mse(self) -> None:
        loss = build_loss_fn("mse")
        assert isinstance(loss, nn.MSELoss)

    def test_huber(self) -> None:
        loss = build_loss_fn("huber", delta=0.5)
        assert isinstance(loss, nn.HuberLoss)

    def test_l1(self) -> None:
        loss = build_loss_fn("l1")
        assert isinstance(loss, nn.L1Loss)

    def test_case_insensitive(self) -> None:
        loss = build_loss_fn("MSE")
        assert isinstance(loss, nn.MSELoss)

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown loss"):
            build_loss_fn("unknown")
