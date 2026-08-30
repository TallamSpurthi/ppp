"""Tests for inference and uncertainty estimation tools."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from polymertl.data.datasets import PolymerDataset
from polymertl.inference.ensemble import ensemble_predict
from polymertl.inference.mc_dropout import enable_mc_dropout, mc_dropout_predict
from polymertl.models.mlp import MLP


class TestMCDropout:
    def test_enable_mc_dropout(self) -> None:
        model = MLP(16, 32, 1, num_layers=3, dropout_rate=0.5)
        enable_mc_dropout(model)
        # Dropout layers should be in training mode
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                assert m.training

    def test_other_layers_eval(self) -> None:
        model = MLP(16, 32, 1, num_layers=3, dropout_rate=0.5)
        enable_mc_dropout(model)
        # Linear layers should be in eval mode
        for m in model.modules():
            if isinstance(m, nn.Linear):
                assert not m.training

    def test_mc_dropout_predict_shape(self) -> None:
        model = MLP(16, 32, 1, num_layers=3, dropout_rate=0.5)
        X = torch.randn(10, 1, 16)
        y = torch.randn(10)
        loader = DataLoader(PolymerDataset(X, y), batch_size=5)
        mean, std, all_preds = mc_dropout_predict(model, loader, "cpu", n_forward_passes=5)
        assert mean.shape == (10,)
        assert std.shape == (10,)
        assert all_preds.shape == (5, 10)

    def test_mc_dropout_produces_variance(self) -> None:
        model = MLP(16, 32, 1, num_layers=3, dropout_rate=0.5)
        X = torch.randn(10, 1, 16)
        y = torch.randn(10)
        loader = DataLoader(PolymerDataset(X, y), batch_size=5)
        mean, std, _ = mc_dropout_predict(model, loader, "cpu", n_forward_passes=50)
        # With dropout=0.5, std should be > 0
        assert std.sum() > 0


class TestEnsemblePredict:
    def test_ensemble_predict_shape(self) -> None:
        models = [MLP(16, 32, 1, num_layers=3) for _ in range(3)]
        X = torch.randn(10, 1, 16)
        y = torch.randn(10)
        loader = DataLoader(PolymerDataset(X, y), batch_size=5)
        mean, std, all_preds = ensemble_predict(models, loader, "cpu")
        assert mean.shape == (10,)
        assert std.shape == (10,)
        assert all_preds.shape == (3, 10)

    def test_single_model_zero_std(self) -> None:
        model = MLP(16, 32, 1, num_layers=3)
        model.eval()
        X = torch.randn(10, 1, 16)
        y = torch.randn(10)
        loader = DataLoader(PolymerDataset(X, y), batch_size=5)
        # With a single model, std should be 0
        mean, std, _ = ensemble_predict([model], loader, "cpu")
        assert std.sum() == 0.0
