"""Tests for MLP and RNN model architectures."""

from __future__ import annotations

import pytest
import torch

from polymertl.models.attention import AttentionPooling
from polymertl.models.mlp import MLP
from polymertl.models.multitask import MultiTaskModel
from polymertl.models.registry import build_model, registered_models
from polymertl.models.rnn import RNN
from polymertl.models.transformer import TransformerEncoder

# Check optional dependencies
try:
    from transformers import AutoModel  # noqa: F401

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    import torch_geometric  # noqa: F401

    HAS_PYG = True
except ImportError:
    HAS_PYG = False


class TestMLP:
    def test_forward_shape(self) -> None:
        model = MLP(input_dim=16, hidden_dim=32, output_dim=1, num_layers=3)
        x = torch.randn(5, 1, 16)  # batch=5, seq=1, dim=16
        out = model(x)
        assert out.shape == (5, 1)

    def test_deterministic_with_seed(self) -> None:
        torch.manual_seed(0)
        m1 = MLP(16, 32, 1, num_layers=3)
        torch.manual_seed(0)
        m2 = MLP(16, 32, 1, num_layers=3)

        x = torch.randn(2, 1, 16)
        assert torch.allclose(m1(x), m2(x))

    def test_num_layers(self) -> None:
        model = MLP(16, 32, 1, num_layers=5)
        assert len(model.layers) == 5

    def test_dropout_zero_default(self) -> None:
        model = MLP(16, 32, 1, num_layers=3)
        assert model.dropout_rate == 0.0

    def test_dropout_nonzero(self) -> None:
        model = MLP(16, 32, 1, num_layers=3, dropout_rate=0.3)
        assert model.dropout_rate == 0.3
        assert len(model.dropouts) == 2  # num_layers - 1

    def test_dropout_forward_shape(self) -> None:
        model = MLP(16, 32, 1, num_layers=3, dropout_rate=0.5)
        x = torch.randn(5, 1, 16)
        model.eval()
        out = model(x)
        assert out.shape == (5, 1)

    def test_dropout_train_vs_eval_differs(self) -> None:
        torch.manual_seed(0)
        model = MLP(16, 32, 1, num_layers=3, dropout_rate=0.5)
        x = torch.randn(5, 1, 16)
        model.train()
        out_train = model(x).detach()
        model.eval()
        out_eval = model(x).detach()
        # With high dropout, train and eval outputs should differ
        assert not torch.allclose(out_train, out_eval, atol=1e-6)


class TestRNN:
    def test_forward_shape(self) -> None:
        model = RNN(seq_len=4, emb_dim=16, lstm_dim=8, linear_dim=4, out_dim=1)
        x = torch.randn(5, 4, 16)  # batch=5, seq_len=4, dim=16
        out = model(x)
        assert out.shape == (5, 1)

    def test_deterministic_with_seed(self) -> None:
        torch.manual_seed(0)
        m1 = RNN(4, 16, 8, 4, 1)
        torch.manual_seed(0)
        m2 = RNN(4, 16, 8, 4, 1)

        x = torch.randn(2, 4, 16)
        assert torch.allclose(m1(x), m2(x))

    def test_str(self) -> None:
        model = RNN(4, 16, 8, 4, 1)
        s = str(model)
        assert "LSTM" in s
        assert "RNN Model" in s


class TestModelRegistry:
    def test_build_mlp(self) -> None:
        model = build_model("MLP", input_dim=16, hidden_dim=32, output_dim=1, num_layers=3)
        assert isinstance(model, MLP)

    def test_build_rnn(self) -> None:
        model = build_model("RNN", seq_len=4, emb_dim=16, lstm_dim=8, linear_dim=4, out_dim=1)
        assert isinstance(model, RNN)

    def test_case_insensitive(self) -> None:
        model = build_model("mlp", input_dim=16, hidden_dim=32, output_dim=1)
        assert isinstance(model, MLP)

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown model"):
            build_model("NotAModel")

    def test_registered_models(self) -> None:
        models = registered_models()
        assert "MLP" in models
        assert "RNN" in models
        assert "ATTENTION" in models
        assert "TRANSFORMER" in models

    def test_build_attention(self) -> None:
        model = build_model("Attention", seq_len=4, emb_dim=16, attn_dim=8, hidden_dim=16)
        assert isinstance(model, AttentionPooling)

    def test_build_transformer(self) -> None:
        model = build_model(
            "Transformer",
            seq_len=4,
            emb_dim=16,
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            hidden_dim=16,
        )
        assert isinstance(model, TransformerEncoder)


class TestAttentionPooling:
    def test_forward_shape(self) -> None:
        model = AttentionPooling(seq_len=4, emb_dim=16, attn_dim=8, hidden_dim=16, output_dim=1)
        x = torch.randn(5, 4, 16)
        out = model(x)
        assert out.shape == (5, 1)

    def test_deterministic(self) -> None:
        torch.manual_seed(0)
        m1 = AttentionPooling(4, 16, 8, 16, 1)
        torch.manual_seed(0)
        m2 = AttentionPooling(4, 16, 8, 16, 1)
        x = torch.randn(2, 4, 16)
        m1.eval()
        m2.eval()
        assert torch.allclose(m1(x), m2(x))

    def test_with_dropout(self) -> None:
        model = AttentionPooling(4, 16, 8, 16, 1, dropout_rate=0.5)
        x = torch.randn(5, 4, 16)
        model.eval()
        out = model(x)
        assert out.shape == (5, 1)


class TestTransformerEncoder:
    def test_forward_shape(self) -> None:
        model = TransformerEncoder(
            seq_len=4,
            emb_dim=16,
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            hidden_dim=16,
            output_dim=1,
        )
        x = torch.randn(5, 4, 16)
        out = model(x)
        assert out.shape == (5, 1)

    def test_different_seq_len(self) -> None:
        model = TransformerEncoder(
            seq_len=8,
            emb_dim=32,
            d_model=64,
            nhead=4,
            num_encoder_layers=2,
            hidden_dim=32,
            output_dim=1,
        )
        x = torch.randn(3, 8, 32)
        out = model(x)
        assert out.shape == (3, 1)


class TestMultiTaskModel:
    def test_forward_shape(self) -> None:
        model = MultiTaskModel(input_dim=16, n_properties=2, hidden_dim=32, num_layers=3)
        x = torch.randn(5, 16)
        selector = torch.zeros(5, 2)
        selector[:, 0] = 1.0
        out = model(x, selector)
        assert out.shape == (5, 1)

    def test_forward_3d_input(self) -> None:
        model = MultiTaskModel(input_dim=16, n_properties=3, hidden_dim=32, num_layers=2)
        x = torch.randn(5, 1, 16)  # 3D input gets squeezed
        selector = torch.zeros(5, 3)
        selector[:, 1] = 1.0
        out = model(x, selector)
        assert out.shape == (5, 1)

    def test_concat_at_different_layers(self) -> None:
        for concat_at in [0, 1, 2]:
            model = MultiTaskModel(
                input_dim=16,
                n_properties=2,
                hidden_dim=32,
                num_layers=3,
                concat_at=concat_at,
            )
            x = torch.randn(5, 16)
            selector = torch.zeros(5, 2)
            selector[:, 0] = 1.0
            out = model(x, selector)
            assert out.shape == (5, 1)

    def test_registry(self) -> None:
        assert "MULTITASK" in registered_models()


@pytest.mark.skipif(not HAS_PYG, reason="torch-geometric not installed")
class TestGINModel:
    def test_forward_shape(self) -> None:
        from polymertl.models.gnn import GINModel

        model = GINModel(
            input_dim=16, hidden_dim=32, num_layers=2, output_dim=1, use_fractions=False
        )
        # Create a simple graph batch
        x = torch.randn(10, 16)  # 10 nodes
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
        batch = torch.zeros(10, dtype=torch.long)  # single graph
        out = model(x, edge_index, batch)
        assert out.shape == (1, 1)

    def test_forward_with_fractions(self) -> None:
        from polymertl.models.gnn import GINModel

        model = GINModel(
            input_dim=16, hidden_dim=32, num_layers=2, output_dim=1, use_fractions=True
        )
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
        batch = torch.zeros(10, dtype=torch.long)
        frac = torch.tensor([[0.6, 0.4]])
        out = model(x, edge_index, batch, frac=frac)
        assert out.shape == (1, 1)

    def test_multi_graph_batch(self) -> None:
        from polymertl.models.gnn import GINModel

        model = GINModel(
            input_dim=16, hidden_dim=32, num_layers=2, output_dim=1, use_fractions=False
        )
        x = torch.randn(8, 16)  # 8 nodes total
        edge_index = torch.tensor(
            [[0, 1, 4, 5], [1, 0, 5, 4]], dtype=torch.long
        )
        batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)  # 2 graphs
        out = model(x, edge_index, batch)
        assert out.shape == (2, 1)

    def test_registry(self) -> None:
        assert "GIN" in registered_models()


@pytest.mark.skipif(not HAS_PYG, reason="torch-geometric not installed")
class TestGraphFeaturizer:
    @pytest.mark.skipif(
        not HAS_PYG,
        reason="torch-geometric not installed",
    )
    def test_smiles_to_graph(self) -> None:
        try:
            from rdkit import Chem  # noqa: F401
        except ImportError:
            pytest.skip("RDKit not installed")

        from polymertl.data.graph_featurizer import smiles_to_graph

        graph = smiles_to_graph("CCO")
        assert graph.x.shape[0] == 3  # 3 heavy atoms
        assert graph.x.ndim == 2
        assert graph.edge_index.shape[0] == 2

    def test_copolymer_to_graph(self) -> None:
        try:
            from rdkit import Chem  # noqa: F401
        except ImportError:
            pytest.skip("RDKit not installed")

        from polymertl.data.graph_featurizer import copolymer_to_graph

        graph = copolymer_to_graph("CCO", "c1ccccc1", frac_a=0.6, frac_b=0.4, target=1.5)
        assert graph.x.ndim == 2
        assert graph.edge_index.shape[0] == 2
        assert graph.frac.shape == (2,)
        assert graph.y.shape == (1,)


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
class TestFineTunableChemBERTa:
    def test_forward_shape(self) -> None:
        from polymertl.models.finetunable_embedding import FineTunableChemBERTa

        model = FineTunableChemBERTa(
            model_name="seyonec/ChemBERTa-zinc-base-v1",
            hidden_dim=64,
            output_dim=1,
        )
        model.eval()
        tokens = model.tokenize(["CCO", "c1ccccc1"])
        out = model(tokens["input_ids"], tokens["attention_mask"])
        assert out.shape == (2, 1)

    def test_param_groups(self) -> None:
        from polymertl.models.finetunable_embedding import FineTunableChemBERTa

        model = FineTunableChemBERTa(hidden_dim=64)
        groups = model.get_param_groups(encoder_lr=1e-5, head_lr=1e-3)
        assert len(groups) == 2
        assert groups[0]["lr"] == 1e-5
        assert groups[1]["lr"] == 1e-3

    def test_freeze_layers(self) -> None:
        from polymertl.models.finetunable_embedding import FineTunableChemBERTa

        model = FineTunableChemBERTa(hidden_dim=64, freeze_layers=2)
        # Frozen parameters should not require grad
        frozen = sum(1 for p in model.encoder.parameters() if not p.requires_grad)
        assert frozen > 0

    def test_registry(self) -> None:
        assert "FINETUNE" in registered_models()
