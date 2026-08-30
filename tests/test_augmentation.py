"""Tests for data augmentation utilities."""

from __future__ import annotations

import pytest
import torch

from polymertl.data.augmentation import (
    AugmentedPolymerDataset,
    NoisyPolymerDataset,
    SMILESAugmentor,
)
from polymertl.data.datasets import PolymerDataset

# Check if RDKit is available for conditional tests
try:
    from rdkit import Chem  # noqa: F401

    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


class TestNoisyPolymerDataset:
    def test_no_noise_when_zero(self) -> None:
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        noisy = NoisyPolymerDataset(base, noise_std=0.0)
        x1, _ = base[0]
        x2, _ = noisy[0]
        assert torch.allclose(x1, x2)

    def test_noise_applied(self) -> None:
        torch.manual_seed(0)
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        noisy = NoisyPolymerDataset(base, noise_std=1.0)
        x1, _ = base[0]
        x2, _ = noisy[0]
        assert not torch.allclose(x1, x2)

    def test_noise_disabled(self) -> None:
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        noisy = NoisyPolymerDataset(base, noise_std=1.0, apply_noise=False)
        x1, _ = base[0]
        x2, _ = noisy[0]
        assert torch.allclose(x1, x2)

    def test_length(self) -> None:
        base = PolymerDataset(torch.randn(10, 1, 16), torch.randn(10))
        noisy = NoisyPolymerDataset(base, noise_std=0.1)
        assert len(noisy) == 10

    def test_targets_unchanged(self) -> None:
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        noisy = NoisyPolymerDataset(base, noise_std=1.0)
        _, y1 = base[0]
        _, y2 = noisy[0]
        assert torch.allclose(y1, y2)


class TestSMILESAugmentor:
    def test_returns_list(self) -> None:
        aug = SMILESAugmentor(n_augmentations=3)
        result = aug.enumerate_smiles("CCO")
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_canonical_is_first(self) -> None:
        aug = SMILESAugmentor(n_augmentations=3)
        result = aug.enumerate_smiles("CCO")
        # First entry should always be present
        assert result[0] is not None
        assert len(result[0]) > 0

    @pytest.mark.skipif(not HAS_RDKIT, reason="RDKit not installed")
    def test_multiple_unique_smiles_with_rdkit(self) -> None:
        aug = SMILESAugmentor(n_augmentations=5)
        # Use a molecule complex enough to produce multiple SMILES
        result = aug.enumerate_smiles("c1ccc(CC(=O)O)cc1")
        assert len(result) > 1
        assert len(set(result)) == len(result)  # all unique

    @pytest.mark.skipif(not HAS_RDKIT, reason="RDKit not installed")
    def test_canonical_smiles_included(self) -> None:
        aug = SMILESAugmentor(n_augmentations=3)
        from rdkit import Chem

        smi = "c1ccccc1"
        mol = Chem.MolFromSmiles(smi)
        canonical = Chem.MolToSmiles(mol)
        result = aug.enumerate_smiles(smi)
        assert canonical == result[0]

    def test_invalid_smiles_returns_original(self) -> None:
        aug = SMILESAugmentor(n_augmentations=3)
        result = aug.enumerate_smiles("NOT_A_SMILES")
        assert result == ["NOT_A_SMILES"]

    def test_fallback_without_rdkit(self) -> None:
        aug = SMILESAugmentor(n_augmentations=5)
        # Force rdkit unavailable
        orig = aug._rdkit_available
        aug._rdkit_available = False
        result = aug.enumerate_smiles("CCO")
        aug._rdkit_available = orig
        assert result == ["CCO"]


class TestAugmentedPolymerDataset:
    def test_length(self) -> None:
        base = PolymerDataset(torch.randn(10, 1, 16), torch.randn(10))
        aug = AugmentedPolymerDataset(base)
        assert len(aug) == 10

    def test_no_augmentation_map(self) -> None:
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        aug = AugmentedPolymerDataset(base)
        x1, y1 = base[0]
        x2, y2 = aug[0]
        assert torch.allclose(x1, x2)
        assert torch.allclose(y1, y2)

    def test_augmentation_applied_in_training(self) -> None:
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        alt_features = [torch.randn(1, 16) for _ in range(3)]
        aug_map = {0: alt_features}
        aug = AugmentedPolymerDataset(base, augmentation_map=aug_map, training=True)
        x_base, _ = base[0]
        # With augmentation, at least some calls should differ
        any_different = False
        for _ in range(10):
            x_aug, _ = aug[0]
            if not torch.allclose(x_base, x_aug):
                any_different = True
                break
        assert any_different

    def test_augmentation_disabled_in_eval(self) -> None:
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        alt_features = [torch.randn(1, 16) for _ in range(3)]
        aug_map = {0: alt_features}
        aug = AugmentedPolymerDataset(base, augmentation_map=aug_map, training=False)
        x_base, _ = base[0]
        x_aug, _ = aug[0]
        assert torch.allclose(x_base, x_aug)

    def test_targets_unchanged(self) -> None:
        base = PolymerDataset(torch.randn(5, 1, 16), torch.randn(5))
        alt_features = [torch.randn(1, 16) for _ in range(3)]
        aug_map = {0: alt_features}
        aug = AugmentedPolymerDataset(base, augmentation_map=aug_map, training=True)
        _, y_base = base[0]
        _, y_aug = aug[0]
        assert torch.allclose(y_base, y_aug)
