# PolymerTL

Polymer property prediction using pre-trained molecular embeddings and neural networks.

PolymerTL evaluates how different pre-trained molecular representations (ChemBERTa, 3DInfomax, UniMol, Morgan Fingerprints) perform as features for predicting electronic and optical properties of homo- and copolymers using MLP, RNN, Attention, Transformer, and MultiTask architectures.

**Key features**: Mixed precision training (AMP), AdamW optimizer, CosineAnnealingWarmRestarts, `torch.compile()`, scaffold-based data splitting, MC Dropout / ensemble uncertainty, Optuna HPO, and optimized DataLoaders.

## Installation

```bash
# Clone and install in development mode
git clone <repo-url> && cd polymertl
pip install -e ".[dev]"

# Or with all optional dependencies (W&B, RDKit)
pip install -e ".[all]"
```

## Quick Start

```bash
# Single training run (uses AMP, AdamW, torch.compile automatically)
python scripts/train.py --config configs/default.yaml --embedding chemberta --prop ea

# 10-fold cross-validation
python scripts/train_cv.py --config configs/default.yaml --embedding morgan --prop ip

# Multi-task learning (all properties simultaneously)
python scripts/train_multitask.py --config configs/default.yaml --embedding chemberta

# Optuna hyperparameter optimization
python scripts/train_optuna.py --config configs/default.yaml --embedding chemberta --prop ea

# Run full experiment grid (4 embeddings x 4 properties x 4 models)
python scripts/run_experiments.py --config configs/default.yaml

# W&B hyperparameter sweep
python scripts/train_sweep.py --config configs/sweep.yaml
```

## Data Setup

```bash
# Download datasets
chmod +x scripts/download_data.sh
./scripts/download_data.sh
```

Place pre-trained embedding files in `data/embeddings/`. Datasets go in `data/datasets/`.

### Datasets

| Dataset | Samples | Properties |
|---------|---------|------------|
| Copolymers (Vipea) | 85,932 | EA, IP |
| Homopolymers (MTL_Khazana) | 738 | Eea, Ei |
| Copolymers_2 | 411 | EA/IP vs SHE, Oscillator Strength, Optical Gap |

### Pre-trained Embeddings

| Embedding | Dimensions | Coverage |
|-----------|-----------|----------|
| ChemBERTa | 768 | 1,053 monomers |
| 3DInfomax | variable | 694 monomers |
| UniMol | variable | 1,053 monomers |
| Morgan FP | 1,024 | 1,053 monomers |

## Project Structure

```
polymertl/
├── src/polymertl/           # Installable Python package
│   ├── models/              # MLP, RNN, Attention, Transformer, MultiTask
│   ├── data/                # Dataset loading, embeddings, splitting, scaling, augmentation
│   ├── training/            # Training loop (AMP), evaluation, CV, schedulers, losses
│   ├── inference/           # MC Dropout, ensemble uncertainty
│   ├── integrations/        # W&B, Optuna helpers
│   ├── visualization/       # Parity plots, training curves, paper figures
│   └── utils/               # Device detection, seeding, significance tests
├── scripts/                 # CLI entry points (train, train_cv, train_sweep, etc.)
├── configs/                 # YAML experiment configurations
├── data/                    # Datasets and embeddings (gitignored)
├── notebooks/               # Jupyter notebooks for exploration
├── tests/                   # pytest test suite (99 tests)
├── archive/                 # Legacy TF/Keras code (preserved for reference)
├── docs/                    # HPC usage guide, data sources
└── references/              # Related papers
```

## Development

```bash
make install    # Install with all dependencies
make lint       # Run ruff linter
make format     # Auto-format code
make test       # Run test suite
```

## Configuration

Experiments are configured via YAML files in `configs/`. CLI arguments override config values.
See `configs/default.yaml` for all available options.

## HPC Usage

See [docs/hpc_usage.md](docs/hpc_usage.md) for Unity cluster instructions.

## License

MIT
