"""Tests for feature and target scaling utilities."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from polymertl.data.scaling import (
    build_scaler,
    fit_transform_features,
    inverse_transform_predictions,
)


class TestBuildScaler:
    def test_standard(self) -> None:
        scaler = build_scaler("standard")
        assert isinstance(scaler, StandardScaler)

    def test_minmax(self) -> None:
        scaler = build_scaler("minmax")
        assert isinstance(scaler, MinMaxScaler)

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown scaler"):
            build_scaler("unknown")


class TestFitTransformFeatures:
    def test_2d_standard(self) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.standard_normal((20, 16))
        X_val = rng.standard_normal((5, 16))
        X_train_s, X_val_s, X_test_s, scaler = fit_transform_features(
            X_train, X_val, method="standard"
        )
        assert X_train_s.shape == (20, 16)
        assert X_val_s.shape == (5, 16)
        assert X_test_s is None
        # Scaled training data should have mean ~0 and std ~1
        assert abs(X_train_s.mean()) < 0.2
        assert abs(X_train_s.std() - 1.0) < 0.2

    def test_3d_standard(self) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.standard_normal((20, 4, 16))
        X_val = rng.standard_normal((5, 4, 16))
        X_test = rng.standard_normal((3, 4, 16))
        X_train_s, X_val_s, X_test_s, scaler = fit_transform_features(
            X_train, X_val, X_test, method="standard"
        )
        assert X_train_s.shape == (20, 4, 16)
        assert X_val_s.shape == (5, 4, 16)
        assert X_test_s.shape == (3, 4, 16)

    def test_minmax(self) -> None:
        rng = np.random.default_rng(42)
        X_train = rng.standard_normal((20, 16))
        X_val = rng.standard_normal((5, 16))
        X_train_s, X_val_s, _, scaler = fit_transform_features(X_train, X_val, method="minmax")
        assert X_train_s.min() >= -0.01
        assert X_train_s.max() <= 1.01


class TestInverseTransformPredictions:
    def test_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        y = rng.standard_normal((10, 1))
        scaler = StandardScaler()
        y_scaled = scaler.fit_transform(y).ravel()
        y_recovered = inverse_transform_predictions(y_scaled, scaler)
        np.testing.assert_allclose(y_recovered, y.ravel(), atol=1e-10)

    def test_2d_input(self) -> None:
        rng = np.random.default_rng(42)
        y = rng.standard_normal((10, 1))
        scaler = MinMaxScaler()
        y_scaled = scaler.fit_transform(y)
        y_recovered = inverse_transform_predictions(y_scaled, scaler)
        np.testing.assert_allclose(y_recovered, y.ravel(), atol=1e-10)
