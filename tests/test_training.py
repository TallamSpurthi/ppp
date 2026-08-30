"""Tests for training utilities, evaluation, and schedulers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from polymertl.data.datasets import PolymerDataset
from polymertl.models.mlp import MLP
from polymertl.models.rnn import RNN
from polymertl.training.evaluation import compute_metrics, evaluate_model
from polymertl.training.schedulers import LinearWarmupScheduler, build_scheduler
from polymertl.training.trainer import train_model


class TestComputeMetrics:
    def test_perfect_prediction(self) -> None:
        targets = np.array([1.0, 2.0, 3.0])
        predicted = np.array([1.0, 2.0, 3.0])
        metrics = compute_metrics(predicted, targets)
        assert metrics["r2"] == pytest.approx(1.0)
        assert metrics["mae"] == pytest.approx(0.0)
        assert metrics["rmse"] == pytest.approx(0.0)

    def test_imperfect_prediction(self) -> None:
        targets = np.array([1.0, 2.0, 3.0])
        predicted = np.array([1.1, 2.2, 2.8])
        metrics = compute_metrics(predicted, targets)
        assert 0.0 < metrics["r2"] < 1.0
        assert metrics["mae"] > 0
        assert metrics["rmse"] > 0
        assert metrics["rmse"] >= metrics["mae"]

    def test_keys(self) -> None:
        m = compute_metrics(np.array([1.0]), np.array([1.0]))
        assert set(m.keys()) == {"r2", "mae", "rmse"}


class TestBuildScheduler:
    def test_cosine_annealing(self) -> None:
        opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
        sched = build_scheduler(opt, "CosineAnnealingLR", 100)
        assert sched is not None

    def test_constant_returns_none(self) -> None:
        opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
        sched = build_scheduler(opt, "Constant", 100)
        assert sched is None

    def test_unknown_raises(self) -> None:
        opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
        with pytest.raises(ValueError, match="Unknown scheduler"):
            build_scheduler(opt, "NotAScheduler", 100)

    def test_all_supported(self) -> None:
        names = ["StepLR", "ExponentialLR", "CosineAnnealingLR", "ReduceLROnPlateau", "Constant"]
        for name in names:
            opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
            build_scheduler(opt, name, 50)  # should not raise

    def test_warmup_returns_warmup_scheduler(self) -> None:
        opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
        sched = build_scheduler(opt, "CosineAnnealingLR", 100, warmup_epochs=5)
        assert isinstance(sched, LinearWarmupScheduler)

    def test_zero_warmup_passthrough(self) -> None:
        opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
        sched = build_scheduler(opt, "CosineAnnealingLR", 100, warmup_epochs=0)
        assert not isinstance(sched, LinearWarmupScheduler)


class TestLinearWarmupScheduler:
    def test_warmup_increases_lr(self) -> None:
        opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
        main_sched = torch.optim.lr_scheduler.StepLR(opt, step_size=30)
        warmup = LinearWarmupScheduler(opt, warmup_epochs=5, main_scheduler=main_sched)
        lrs = []
        for _ in range(5):
            lrs.append(opt.param_groups[0]["lr"])
            warmup.step()
        # LR should monotonically increase during warmup
        assert all(lrs[i] <= lrs[i + 1] for i in range(len(lrs) - 1))

    def test_warmup_reaches_base_lr(self) -> None:
        opt = torch.optim.Adam([torch.randn(2, requires_grad=True)], lr=0.01)
        warmup = LinearWarmupScheduler(opt, warmup_epochs=5, main_scheduler=None)
        for _ in range(5):
            warmup.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(0.01, rel=0.01)


class TestTrainModel:
    def _make_loader(self, n: int = 20, seq_len: int = 4, dim: int = 16) -> DataLoader:
        X = torch.randn(n, seq_len, dim)
        y = torch.randn(n)
        return DataLoader(PolymerDataset(X, y), batch_size=8, shuffle=True)

    def test_mlp_single_epoch(self, tmp_path) -> None:
        model = MLP(input_dim=16, hidden_dim=32, output_dim=1, num_layers=3)
        train_loader = self._make_loader(seq_len=1)
        val_loader = self._make_loader(seq_len=1, n=10)

        train_losses, val_losses = train_model(
            model,
            train_loader,
            val_loader,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            scheduler=None,
            num_epochs=1,
            patience=5,
            device="cpu",
            model_path=str(tmp_path / "model.pt"),
            show_progress=False,
        )
        assert len(train_losses) == 1
        assert len(val_losses) == 1

    def test_rnn_single_epoch(self, tmp_path) -> None:
        model = RNN(seq_len=4, emb_dim=16, lstm_dim=8, linear_dim=4, out_dim=1)
        train_loader = self._make_loader()
        val_loader = self._make_loader(n=10)

        train_losses, val_losses = train_model(
            model,
            train_loader,
            val_loader,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            scheduler=None,
            num_epochs=1,
            patience=5,
            device="cpu",
            model_path=str(tmp_path / "model.pt"),
            show_progress=False,
        )
        assert len(train_losses) == 1

    def test_early_stopping_triggers(self, tmp_path) -> None:
        """Train with patience=1 and verify it stops before max epochs."""
        model = MLP(input_dim=16, hidden_dim=8, output_dim=1, num_layers=2)
        train_loader = self._make_loader(seq_len=1, n=8)
        val_loader = self._make_loader(seq_len=1, n=8)

        train_losses, _ = train_model(
            model,
            train_loader,
            val_loader,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.0),  # zero LR = no improvement
            scheduler=None,
            num_epochs=50,
            patience=1,
            device="cpu",
            model_path=str(tmp_path / "model.pt"),
            show_progress=False,
        )
        # With zero LR and patience=1, should stop after 2 epochs
        assert len(train_losses) <= 3

    def test_gradient_clipping(self, tmp_path) -> None:
        """Verify training succeeds with gradient clipping enabled."""
        model = RNN(seq_len=4, emb_dim=16, lstm_dim=8, linear_dim=4, out_dim=1)
        train_loader = self._make_loader()
        val_loader = self._make_loader(n=10)

        train_losses, val_losses = train_model(
            model,
            train_loader,
            val_loader,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            scheduler=None,
            num_epochs=2,
            patience=5,
            device="cpu",
            model_path=str(tmp_path / "model.pt"),
            show_progress=False,
            max_grad_norm=1.0,
        )
        assert len(train_losses) == 2

    def test_checkpoint_on_r2(self, tmp_path) -> None:
        """Verify training succeeds with R2 checkpointing."""
        model = MLP(input_dim=16, hidden_dim=32, output_dim=1, num_layers=3)
        train_loader = self._make_loader(seq_len=1)
        val_loader = self._make_loader(seq_len=1, n=10)

        train_losses, val_losses = train_model(
            model,
            train_loader,
            val_loader,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            scheduler=None,
            num_epochs=2,
            patience=5,
            device="cpu",
            model_path=str(tmp_path / "model.pt"),
            show_progress=False,
            checkpoint_metric="val_r2",
        )
        assert len(train_losses) == 2
        assert (tmp_path / "model.pt").exists()


class TestEvaluateModel:
    def test_output_shapes(self) -> None:
        model = MLP(input_dim=16, hidden_dim=32, output_dim=1, num_layers=3)
        X = torch.randn(10, 1, 16)
        y = torch.randn(10)
        loader = DataLoader(PolymerDataset(X, y), batch_size=5)
        predicted, targets = evaluate_model(model, loader, "cpu")
        assert predicted.shape[0] == 10
        assert targets.shape[0] == 10
