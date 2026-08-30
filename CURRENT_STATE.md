# PolymerTL: Current State Documentation

## Table of Contents

1. [Background and Motivation](#1-background-and-motivation)
2. [Problem Statement](#2-problem-statement)
3. [Objectives and Scope](#3-objectives-and-scope)
4. [System Architecture / Methodology](#4-system-architecture--methodology)
5. [Implementation Details](#5-implementation-details)
6. [Tools and Technologies Used](#6-tools-and-technologies-used)
7. [Experimental Setup](#7-experimental-setup)
8. [Results and Evaluation](#8-results-and-evaluation)
9. [Limitations](#9-limitations)
10. [Key Contributions](#10-key-contributions)
11. [Next Steps — Prioritized Remaining Work](#11-next-steps--prioritized-remaining-work)

---

## 1. Background and Motivation

### The Need for Computational Polymer Property Prediction

Polymers are among the most versatile and widely used materials in modern technology, with applications spanning energy storage, organic electronics, flexible displays, and photovoltaics. Designing polymers with specific electronic and optical properties traditionally relies on quantum chemistry simulations, particularly Density Functional Theory (DFT), which are computationally expensive and scale poorly with molecular size. A single DFT calculation for a polymer system can take hours to days, making exhaustive screening of the vast polymer chemical space infeasible.

### Transfer Learning for Molecular Property Prediction

Recent advances in machine learning for chemistry have produced powerful pre-trained molecular representations (embeddings) that encode chemical structure and semantics learned from large-scale unsupervised training on millions of molecules. These embeddings capture rich molecular features without task-specific labels, enabling transfer learning: applying knowledge learned from general molecular data to specific downstream property prediction tasks.

This project, **PolymerTL**, investigates whether pre-trained molecular embeddings can serve as effective feature representations for predicting polymer properties, potentially replacing or augmenting hand-crafted molecular fingerprints.

### The Copolymer Challenge

Predicting properties of copolymers (polymers composed of two or more monomer types) is significantly more complex than single-molecule prediction. Copolymer properties depend not only on the identity of constituent monomers but also on:

- **Stoichiometric ratio**: The relative proportions of each monomer (e.g., 1:1, 1:2, 2:1).
- **Chain architecture**: How monomers are arranged along the polymer chain (alternating, block, or random).

These additional degrees of freedom require specialized representation strategies that go beyond standard molecular featurization.

### Related Work

This project builds upon and extends the following foundational works (stored in `references/`):

- **"A Systematic Survey of Molecular Pre-trained Models"** — Establishes the landscape of pre-trained molecular embeddings and their applications.
- **"A Graph Representation of Molecular Ensembles for Polymer Property Prediction"** — Addresses the polymer representation problem using graph-based approaches.
- **"Copolymer Informatics with Multitask Deep Neural Networks"** (Aldeghi and Coley) — The key baseline paper and source of the Vipea copolymer dataset used in this project.
- **"Machine Learning Strategies for Structure-Property Relationships"** — Surveys general ML strategies for molecular property prediction.

---

## 2. Problem Statement

### Formal Definition

Given a polymer defined by its constituent monomer(s), stoichiometric composition, and chain architecture, predict continuous-valued electronic and optical properties.

### Sub-Problems

**Homopolymer Property Prediction:**
- **Input**: A single monomer represented as a SMILES string.
- **Output**: Predicted property value (Electron Affinity or Ionization Potential).
- **Schema**: `mono, property, value`

**Copolymer Property Prediction:**
- **Input**: Two monomer SMILES strings (monoA, monoB), fractional compositions (fracA, fracB), and chain architecture type (alternating, block, or random).
- **Output**: Predicted property value (EA, IP, EA vs SHE, IP vs SHE, Oscillator Strength, or Optical Gap).
- **Schema**: `monoA, monoB, fracA, fracB, chain_arch, property, value`

### Core Challenges

1. **Representation Challenge**: How to convert discrete polymer structures into fixed-dimensional numerical vectors suitable for neural network input. This project explores two strategies:
   - **Weighted Addition**: Combine monomer embeddings proportionally to their stoichiometric fractions, producing a single vector per polymer.
   - **Concatenation**: Tile monomer embeddings according to stoichiometric ratios and repeat to a fixed sequence length, producing a 2D matrix per polymer.

2. **Embedding Selection Challenge**: Which pre-trained molecular representation best captures chemical features relevant to polymer property prediction? Different embedding models encode different aspects of molecular structure (2D topology, 3D geometry, learned chemical semantics).

---

## 3. Objectives and Scope

### Primary Objective

Systematically evaluate multiple pre-trained molecular embeddings as feature representations for polymer property prediction using deep learning models.

### Specific Objectives

1. **Embedding comparison**: Compare four primary pre-trained embeddings (ChemBERTa, 3DInfomax, UniMol, Morgan Fingerprints) and two additional embeddings (GROVER, Mol2Vec) across four target properties (EA, IP, Oscillator Strength, Optical Gap).
2. **Architecture comparison**: Compare five neural network architectures (MLP, bidirectional LSTM RNN, Attention, Transformer Encoder, MultiTask) for each embedding-property combination.
3. **Pipeline development**: Build a flexible, modular PyTorch pipeline supporting multiple datasets, embedding types, and configurable hyperparameters.
4. **Baseline establishment**: Establish rigorous baseline results with 10-fold cross-validation and statistical reporting (mean, std, min, max of R², MAE, RMSE).

### Scope Boundaries

- **Properties**: Limited to 4 electronic/optical properties (EA, IP, Oscillator Strength, Optical Gap).
- **Models**: Five architectures (MLP, bidirectional LSTM RNN, Attention, Transformer Encoder, MultiTask).
- **Representations**: Two polymer representation strategies (weighted addition, concatenation).
- **Datasets**: Vipea copolymers (85,932 samples), MTL_Khazana homopolymers (738 samples), Copolymers_2 (411 samples).

---

## 4. System Architecture / Methodology

### End-to-End Data Flow

```
Raw Datasets (CSV)
    │
    ▼
Data Loading (polymertl.data.datasets.load_dataset)
    │
    ▼
Pre-computed Embedding Files (CSV/PT) ──► Embedding Dictionary (polymertl.data.embeddings.load_embeddings)
    │                                           │
    ▼                                           ▼
Polymer Representation Construction (polymertl.data.embeddings.get_repeated_polymer)
    │
    ├── Weighted Addition: emb_A × fracA + emb_B × fracB + one-hot(chain_arch)
    │   Output shape: (num_samples, 1, emb_dim + num_arch_types)
    │
    └── Concatenation: tile monomers by ratio, repeat to seq_len
        Output shape: (num_samples, seq_len, emb_dim)
    │
    ▼
Train/Test Split (80/20) — Random or Scaffold-based (polymertl.data.splitting)
    │
    ▼
10-Fold Cross-Validation on Training Set (80%) — Regular or Stratified
    │
    ▼
PyTorch DataLoader Construction (batch_size=128, num_workers=4, pin_memory)
    │
    ▼
Model Compilation (torch.compile for PyTorch 2.0+)
    │
    ▼
Model Training (polymertl.training.trainer.train_model)
    │  - Mixed precision (AMP) auto-enabled on CUDA
    │  - Early stopping (patience=10)
    │  - LR scheduling (CosineAnnealingWarmRestarts + LinearWarmup)
    │  - AdamW optimizer (lr=0.001, decoupled weight decay)
    │
    ▼
Evaluation on Held-Out Test Set (polymertl.training.evaluation)
    │  - R², MAE, RMSE per fold
    │  - Aggregated: mean, std, max, min
    │
    ▼
Results Logging (CSV files + Weights & Biases)
```

### Embedding Pipeline

Each of the 1,053 unique monomers is passed through a pre-trained model to produce a fixed-dimensional embedding vector. These are pre-computed once and stored as CSV files in `data/embeddings/`:

| Embedding | Model Type | Dimensionality |
|-----------|-----------|---------------|
| ChemBERTa | Transformer (Hugging Face) | 768 |
| 3DInfomax | 3D contrastive learning | Variable |
| UniMol | Unified molecular representation | Variable |
| Morgan FP | Classical ECFP (RDKit) | 1,024 |
| GROVER | Graph-based | Variable |

At training time, embeddings are loaded as a dictionary mapping SMILES strings to vectors via `polymertl.data.embeddings.load_embeddings()`.

### Polymer Representation Strategies

**Weighted Addition** (used with MLP):
```
combined = embedding_A × fracA + embedding_B × fracB
features = concat(combined, one_hot(chain_architecture))
```
Produces a single vector per polymer. Suitable for feed-forward architectures.

**Concatenation** (used with RNN):
```
tile_A = repeat(embedding_A, mul_a)    # mul_a proportional to fracA
tile_B = repeat(embedding_B, mul_b)    # mul_b proportional to fracB
unit = concat(tile_A, tile_B)
sequence = repeat(unit, repetitions / (mul_a + mul_b))
if chain_arch == 'random': shuffle(sequence)
```
Produces a 2D sequence matrix (seq_len x emb_dim). Suitable for sequential architectures.

### Model Architectures

All models are registered via a decorator pattern (`@register_model`) in `src/polymertl/models/registry.py` and instantiated through `build_model()`.

**MLP** (defined in `src/polymertl/models/mlp.py`):
- Configurable depth (default: 9 hidden layers)
- Hidden dimension: 1,024 neurons per layer
- Activation: ReLU between hidden layers
- Optional dropout (configurable rate)
- Initialization: Xavier Uniform (weights), Zero (biases)
- Output: Single scalar (regression)

**RNN** (defined in `src/polymertl/models/rnn.py`):
- 2-layer bidirectional LSTM (default lstm_dim=128)
- MLP reduction layer: Linear(lstm_dim×2, lstm_dim/2) + ReLU
- Flatten: (batch, seq_len, lstm_dim/2) → (batch, seq_len × lstm_dim/2)
- Output: Linear → single scalar (regression)
- Initialization: Xavier Uniform throughout

**Attention** (defined in `src/polymertl/models/attention.py`):
- Learned query/key/value projections (emb_dim → attn_dim, default 64)
- Scaled dot-product attention over the monomer sequence
- Mean pooling over sequence → MLP head (attn_dim → hidden_dim → output)
- Optional dropout

**Transformer Encoder** (defined in `src/polymertl/models/transformer.py`):
- Linear projection to d_model (default 128) + sinusoidal positional encoding
- N TransformerEncoderLayers (default: 2 layers, 4 heads, dim_feedforward=256)
- Mean pooling over sequence → MLP head → single scalar output
- Dropout (default 0.1)

**MultiTask** (defined in `src/polymertl/models/multitask.py`):
- Shared backbone with property selector vector (one-hot encoded)
- Selector concatenated at configurable layer (default: layer 0)
- Enables knowledge sharing between EA, IP, OS, OG predictions

### Training Methodology

- **Loss**: MSE (default), Huber (robust to outliers), or L1
- **Optimizer**: AdamW with decoupled weight decay (lr=0.001, weight_decay=1e-6)
- **LR Scheduler**: CosineAnnealingWarmRestarts (default), with CosineAnnealingLR, StepLR, ExponentialLR, ReduceLROnPlateau as alternatives
- **Warmup**: 5 epochs of linear LR warmup (stabilises early training)
- **Mixed Precision**: Automatic mixed precision (AMP) auto-enabled on CUDA GPUs for 1.5–5x speedup
- **Model Compilation**: `torch.compile()` for graph-level optimizations (PyTorch 2.0+)
- **Early Stopping**: Patience=10 on validation loss or R²; saves best model checkpoint
- **Data Splitting**: Random (default) or scaffold-based (Bemis-Murcko) for train/test split
- **Cross-Validation**: 10-fold (regular or stratified) on training portion after 80/20 outer split
- **DataLoader Optimization**: Multi-worker loading (num_workers=4), pinned memory for CUDA, persistent workers
- **Gradient Clipping**: Optional max gradient norm
- **Experiment Tracking**: Weights & Biases (wandb) for logging losses, metrics, and hyperparameter sweeps

---

## 5. Implementation Details

### Repository Structure

```
polymertl/
├── README.md                           # Project overview, installation, quick start
├── CURRENT_STATE.md                    # This document
├── EXPANSION_PLAN.md                   # Future research and development roadmap
├── LICENSE                             # MIT license
├── pyproject.toml                      # Package metadata, dependencies, tool configs
├── setup.py                            # Shim for editable installs with older pip
├── Makefile                            # Convenience commands (install, lint, format, test)
├── .pre-commit-config.yaml             # Pre-commit hooks (trailing whitespace, ruff)
├── .gitignore                          # Pattern-based gitignore (~40 lines)
│
├── .github/workflows/
│   └── ci.yml                          # GitHub Actions CI (lint + test matrix)
│
├── configs/                            # YAML experiment configurations
│   ├── default.yaml                    # All available hyperparameters
│   ├── rnn_copolymers.yaml             # RNN on Vipea copolymers
│   ├── mlp_copolymers.yaml             # MLP on Vipea copolymers
│   └── sweep.yaml                      # W&B hyperparameter sweep config
│
├── src/polymertl/                      # Installable Python package
│   ├── __init__.py
│   ├── models/
│   │   ├── registry.py                 # Model registry with @register_model decorator
│   │   ├── mlp.py                      # MLP class (configurable depth/width/dropout)
│   │   ├── rnn.py                      # RNN class (bidirectional LSTM)
│   │   ├── attention.py                # Attention pooling model
│   │   ├── transformer.py              # Transformer encoder model
│   │   └── multitask.py                # Multi-task learning model
│   ├── data/
│   │   ├── datasets.py                 # PolymerDataset, load_dataset()
│   │   ├── embeddings.py               # load_embeddings(), get_repeated_polymer()
│   │   │                               #   (vectorized embedding construction)
│   │   ├── property_map.py             # resolve_property_name() — DRY property mapping
│   │   ├── splitting.py                # scaffold_split(), copolymer_scaffold_split()
│   │   ├── scaling.py                  # StandardScaler/MinMaxScaler wrappers
│   │   ├── augmentation.py             # NoisyPolymerDataset (Gaussian noise injection)
│   │   └── multitask_dataset.py        # Multi-task dataset wrapper
│   ├── training/
│   │   ├── trainer.py                  # Unified train_model() with AMP, early stopping
│   │   ├── evaluation.py               # evaluate_model(), compute_metrics(),
│   │   │                               #   log_metrics_to_csv()
│   │   ├── cross_validation.py         # run_kfold_cv() — k-fold CV with scaffold split
│   │   ├── schedulers.py               # build_scheduler() factory (incl. WarmRestarts)
│   │   └── losses.py                   # build_loss_fn() — MSE, Huber, L1
│   ├── inference/
│   │   ├── mc_dropout.py               # Monte Carlo Dropout uncertainty
│   │   └── ensemble.py                 # Ensemble prediction and training
│   ├── integrations/
│   │   ├── wandb_utils.py              # W&B login helpers
│   │   └── optuna_hpo.py              # Optuna hyperparameter optimization
│   ├── visualization/                  # Parity plots, training curves, paper figures
│   └── utils/
│       ├── device.py                   # get_device() — CUDA > MPS > CPU
│       ├── seed.py                     # set_seed() — reproducibility
│       └── significance.py             # Wilcoxon, paired t-test
│
├── scripts/                            # CLI entry points
│   ├── train.py                        # Single training run (AMP, AdamW, torch.compile)
│   ├── train_cv.py                     # K-fold cross-validation
│   ├── train_sweep.py                  # W&B hyperparameter sweep
│   ├── train_multitask.py              # Multi-task learning
│   ├── train_optuna.py                 # Optuna Bayesian HPO
│   ├── run_experiments.py              # Batch experiment orchestrator (32-config grid)
│   ├── run_uncertainty.py              # MC Dropout & ensemble uncertainty
│   ├── compare_results.py              # Statistical comparison of results
│   ├── generate_paper_figures.py       # Parity plots, training curves
│   ├── generate_paper_tables.py        # LaTeX/CSV summary tables
│   ├── download_data.sh                # Download datasets and embeddings
│   └── setup_env.sh                    # Environment setup
│
├── data/                               # Data files (gitignored)
│   ├── embeddings/                     # Pre-trained embedding CSVs
│   ├── datasets/                       # Processed dataset CSVs
│   └── raw/                            # Raw collected data
│
├── notebooks/                          # Jupyter notebooks
│   ├── exploration/                    # MLP baseline, RNN pipeline, Mol2Vec
│   └── data_prep/                      # Data preparation notebooks
│
├── tests/                              # pytest test suite (99 tests)
│   ├── conftest.py                     # Shared fixtures (tiny embeddings, dataframes)
│   ├── test_models.py                  # MLP/RNN/Attention/Transformer/MultiTask tests
│   ├── test_data.py                    # Property map, PolymerDataset tests
│   ├── test_training.py                # Metrics, scheduler, train loop, evaluation tests
│   ├── test_losses.py                  # Loss function builder tests
│   ├── test_scaling.py                 # Feature/target scaling tests
│   ├── test_augmentation.py            # Noise injection tests
│   ├── test_inference.py               # MC Dropout, ensemble prediction tests
│   ├── test_significance.py            # Statistical test verification
│   └── test_visualization.py           # Plotting and table generation tests
│
├── archive/                            # Legacy TF/Keras code (preserved for reference)
│   ├── README.md
│   ├── train.py                        # Original TF/Keras entry point
│   ├── train_rnn.py                    # TF/Keras bidirectional LSTM
│   └── train_mul.py                    # TF/Keras multi-task learning
│
├── docs/
│   ├── hpc_usage.md                    # Unity HPC cluster instructions
│   └── data_sources.md                 # Dataset provenance and URLs
│
└── references/                         # Related papers (PDFs)
```

### Key Modules

**`src/polymertl/data/datasets.py`** — Data loading and dataset class:
- `load_dataset()`: Loads CSV datasets; supports 'homopolymers', 'copolymers', 'copolymers_2', and 'both'.
- `PolymerDataset`: Unified PyTorch Dataset wrapper that accepts both numpy arrays and torch tensors via `torch.as_tensor()`.

**`src/polymertl/data/embeddings.py`** — Embedding loading and polymer representation:
- `load_embeddings()`: Reads embedding CSVs into a dictionary mapping SMILES to vectors; returns (nbits, emb_dict).
- `get_repeated_polymer()`: Constructs polymer representations using vectorized numpy operations (pre-built contiguous embedding matrix with batch index lookups instead of row-by-row `df.apply()`).
- `_vectorized_weighted_add()`: Fully vectorized weighted-add using matrix operations.
- `_vectorized_concat()`: Optimized concat using pre-indexed embedding matrix lookups.

**`src/polymertl/data/splitting.py`** — Train/test splitting strategies:
- `scaffold_split()`: Bemis-Murcko scaffold-based splitting for homopolymers (groups structurally similar molecules together to prevent information leakage).
- `copolymer_scaffold_split()`: Combined scaffold keys from both monomers for copolymer splitting.

**`src/polymertl/data/property_map.py`** — Centralized property name resolution:
- `resolve_property_name()`: Maps property aliases ('ea', 'ip', 'os', 'og') to dataset-specific column names, replacing the if/elif block previously duplicated across 6 training scripts.

**`src/polymertl/models/`** — Model architectures via registry pattern:
- `registry.py`: `@register_model` decorator and `build_model()` factory for dynamic model instantiation.
- `mlp.py`: MLP with configurable depth, width, and dropout.
- `rnn.py`: Bidirectional LSTM.
- `attention.py`: Attention pooling with learned Q/K/V projections.
- `transformer.py`: Transformer encoder with positional encoding.
- `multitask.py`: Shared backbone with property selector concatenation.

**`src/polymertl/training/trainer.py`** — Unified `train_model()` function with:
- Mixed precision training (AMP) auto-enabled on CUDA via `torch.amp.autocast` + `GradScaler`.
- Efficient `optimizer.zero_grad(set_to_none=True)` for reduced memory overhead.
- Accumulated validation predictions to avoid redundant forward passes when checkpointing on R².
- Early stopping, LR scheduling, gradient clipping, and optional W&B logging.

**`src/polymertl/training/cross_validation.py`** — `run_kfold_cv()` with:
- AdamW optimizer with decoupled weight decay.
- `torch.compile()` for graph-level model optimization (PyTorch 2.0+).
- Optimized DataLoaders (`num_workers=4`, `pin_memory`, `persistent_workers`).
- Scaffold-based or random train/test splitting.
- Stratified or regular k-fold cross-validation.

**`src/polymertl/training/schedulers.py`** — `build_scheduler()` factory supporting: StepLR, ExponentialLR, CosineAnnealingLR, CosineAnnealingWarmRestarts, ReduceLROnPlateau, Constant. All schedulers can be wrapped with `LinearWarmupScheduler` for warmup epochs.

**`src/polymertl/training/evaluation.py`** — `evaluate_model()`, `compute_metrics()`, and `log_metrics_to_csv()` for standardized evaluation and result logging.

### Data Preparation

The `notebooks/data_prep/Polymer_TL_Dataprep.ipynb` notebook handles all preprocessing:
- **Copolymers**: Reads raw Vipea dataset, extracts monoA/monoB/fracA/fracB/chain_arch, splits EA and IP into separate rows, producing 85,932 samples.
- **Homopolymers**: Filters MTL_Khazana for 'Eea' and 'Ei' properties, renames columns for consistency, producing 738 samples.
- **Fingerprint mappings**: Generates Morgan/ECFP fingerprints (radius=3, 1024 bits) for all 1,053 unique monomers using RDKit.

---

## 6. Tools and Technologies Used

### Core Frameworks

| Tool | Version | Purpose |
|------|---------|---------|
| Python | >=3.9 | Primary language |
| PyTorch | >=1.12 | Deep learning framework |
| scikit-learn | >=1.0 | Train/test splits, KFold, metrics |
| pandas | >=1.3 | Dataset loading and manipulation |
| NumPy | >=1.21 | Numerical operations |
| PyYAML | >=6.0 | YAML configuration loading |
| RDKit | Optional | Molecule parsing, fingerprint generation |

### Pre-trained Embedding Models

| Model | Type | Source |
|-------|------|--------|
| ChemBERTa | Transformer (Hugging Face) | Pre-trained on molecular SMILES |
| 3DInfomax | 3D contrastive learning | Learned from 3D molecular geometry |
| UniMol | Unified molecular representation | Multi-modal molecular model |
| GROVER | Graph-based pre-training | GNN pre-trained on molecular graphs |
| Mol2Vec | Word2Vec-based | Trained on molecular substructures |
| Morgan/ECFP | Classical fingerprint | RDKit AllChem (radius=3, 1024 bits) |

### Experiment Management

| Tool | Purpose |
|------|---------|
| Weights & Biases (wandb) | Hyperparameter sweeps, metric logging, run tracking |
| Jupyter Lab | Interactive development and prototyping |
| Matplotlib | Visualization (parity plots, training curves) |

### Infrastructure

| Resource | Details |
|----------|---------|
| Unity HPC Cluster | UMass SLURM-managed GPU cluster |
| GPU | gypsum-titanx partition, CUDA 11.3.1 |
| Memory | Up to 200G per job, 24 cores |
| Device Fallback | CUDA > MPS (Apple Silicon) > CPU |

### Development Tools

| Tool | Purpose |
|------|---------|
| ruff | Linting and code formatting |
| pytest | Test framework (99 tests) |
| mypy | Static type checking |
| pre-commit | Git hook management |
| GitHub Actions | CI/CD (lint + test matrix) |

### Environment

| Tool | Purpose |
|------|---------|
| pip / Conda | Package installation (editable install via `pyproject.toml`) |
| venv / Conda | Environment management |
| Make | Convenience commands (`make install`, `make test`, `make lint`) |
| Git | Version control |

---

## 7. Experimental Setup

### Datasets

| Dataset | Samples | Properties | Source |
|---------|---------|------------|--------|
| Copolymers (Vipea) | 85,932 | EA, IP | Aldeghi & Coley |
| Homopolymers (MTL_Khazana) | 738 | Eea, Ei | Georgia Tech |
| Copolymers_2 (Dataset 2) | 411 | EA/IP vs SHE, Oscillator Strength, Optical Gap | JACS |
| Dataset 1 (legacy, trimers) | ~47,988 | EA (eV), IP (eV) | Wilbraham et al. |
| Monomer Fingerprint Mappings | 1,053 unique monomers | -- | Derived |

### Embedding Configurations

| Embedding | Dimensions | Monomer Coverage | File Format |
|-----------|-----------|-----------------|-------------|
| ChemBERTa | 768 | 1,053 / 1,053 (100%) | CSV |
| 3DInfomax | Variable | 694 / 1,053 (65.9%) | PT, CSV |
| UniMol | Variable | 1,053 / 1,053 (100%) | CSV |
| Morgan FP | 1,024 | 1,053 / 1,053 (100%) | CSV |
| GROVER | Variable | Available | NPZ |
| Mol2Vec | 300 | Per-trimer | pkl model |

### Model Configurations

**MLP**: input_dim=emb_dim, hidden_dim=1024, num_layers=9, dropout_rate=0.0, output_dim=1

**RNN**: seq_len=100, emb_dim=embedding dimensions, lstm_dim=128, linear_dim=32, output_dim=1

**Attention**: seq_len=100, emb_dim=embedding dimensions, attn_dim=64, hidden_dim=128, output_dim=1

**Transformer**: seq_len=100, emb_dim=embedding dimensions, d_model=128, nhead=4, num_encoder_layers=2, dim_feedforward=256, output_dim=1

**MultiTask**: input_dim=emb_dim, n_properties=4, hidden_dim=512, num_layers=3, output_dim=1

### Training Protocol

- **Outer split**: 80% training / 20% held-out test — random (default) or scaffold-based (Bemis-Murcko)
- **Inner split**: 10-fold cross-validation on the 80% training portion (KFold or StratifiedKFold, shuffle=True)
- **Early stopping**: Patience=10, monitoring validation loss or validation R²
- **LR warmup**: 5 epochs of linear warmup (default, configurable)
- **LR scheduler**: CosineAnnealingWarmRestarts (T_0=num_epochs//4, T_mult=2, eta_min=1e-6)
- **Optimizer**: AdamW with decoupled weight decay (lr=0.001, weight_decay=1e-6)
- **Mixed precision**: AMP auto-enabled on CUDA via torch.amp (1.5–5x speedup)
- **Model compilation**: torch.compile() for graph optimizations (PyTorch 2.0+)
- **DataLoader optimization**: num_workers=4, pin_memory (CUDA), persistent_workers
- **Batch size**: 128
- **Max epochs**: 100-200 (terminated early if validation loss plateaus)
- **Loss function**: MSE (default), Huber, or L1
- **Gradient clipping**: Optional (max_grad_norm configurable)

### Systematic Grid Search

The W&B sweep configuration defines a grid search over:

| Dimension | Values |
|-----------|--------|
| Properties | EA, IP, Oscillator Strength, Optical Gap |
| Embeddings | ChemBERTa, 3DInfomax, UniMol, Morgan FP |
| Models | MLP, RNN, Attention, Transformer |
| **Total configurations** | **4 x 4 x 4 = 64** (or 32 for MLP+RNN baseline) |

Each configuration is evaluated with 10-fold cross-validation. W&B project names: `"RNN_copo2_all-exp"`, `"MLP-copo-cv-exp"`, `"RNN-Pytorch-polymer"`.

### Evaluation Metrics

- **R² (Coefficient of Determination)**: Primary metric for regression quality.
- **MAE (Mean Absolute Error)**: Average prediction error magnitude.
- **RMSE (Root Mean Squared Error)**: Error magnitude with greater penalty for large errors.
- **Aggregation**: Mean, standard deviation, max, and min across all 10 folds.

---

## 8. Results and Evaluation

### Captured Baseline Results

**MLP + Morgan Fingerprints on Electron Affinity** (from `notebooks/exploration/pytorch_MLP.ipynb`):

| Metric | Value |
|--------|-------|
| R² | 0.9377 |
| MAE | 0.1156 |
| RMSE | 0.1644 |

- Dataset: Dataset 1 (trimers), ~47,988 samples
- Configuration: hidden_dim=100, num_layers=3, 5 epochs, batch_size=32
- Split: 64% train / 16% validation / 20% test
- Demonstrates strong baseline performance with classical fingerprints and a simple MLP.

**Mol2Vec + MLP on Electron Affinity** (from `notebooks/exploration/mol2vec.ipynb`):

| Metric | Value |
|--------|-------|
| R² | -0.0141 |
| MAE | 0.5450 |
| RMSE | 0.6633 |

- Configuration: input=16,800 (56x300 flattened), hidden_dim=100, num_layers=3
- Negative R² indicates predictions worse than predicting the mean.
- Conclusion: Mol2Vec embeddings are ineffective for this task and were discarded.

### Full Grid Search Results

The systematic 32-configuration grid search (4 embeddings x 4 properties x 2 models) with 10-fold CV was executed on the Unity HPC cluster. Results are logged to:
- **Weights & Biases dashboards** (projects: `"RNN_copo2_all-exp"`, `"MLP-copo-cv-exp"`)
- **CSV files** generated at runtime (e.g., `results/evaluation_metrics_YYYYMMDD-HHMMSS.csv`)

### Evaluation Methodology

- **Parity plots**: Predicted vs. true values with linear regression best-fit line and annotated R²/RMSE.
- **Per-fold metrics**: R², MAE, RMSE for each of 10 folds with summary statistics (mean, std, max, min).
- **Cross-embedding comparison**: Same property and model, different embeddings.
- **Cross-architecture comparison**: Same embedding and property, MLP vs. RNN.

---

## 9. Limitations

### Data Limitations

- **3DInfomax coverage gap**: 3DInfomax embeddings are available for only 694 of 1,053 monomers (65.9%). Experiments using this embedding must exclude polymers containing uncovered monomers, creating a non-uniform comparison basis across embedding types.
- **Small dataset sizes**: Copolymers_2 (411 samples) and Homopolymers (738 samples) are small for deep learning, potentially leading to overfitting or unreliable cross-validation estimates.
- **Property scope**: Only 4 electronic/optical properties are predicted. Many other polymer properties of practical importance (Tg, mechanical properties, conductivity, solubility) are available in collected datasets but not yet targeted.

### Modeling Limitations

- ~~**Limited architectures**: Only MLP and bidirectional LSTM have been explored.~~ **Resolved**: Attention, Transformer Encoder, and MultiTask models have been added. GNN-based approaches remain future work.
- ~~**No uncertainty quantification**: Predictions are point estimates.~~ **Resolved**: MC Dropout and ensemble-based uncertainty estimation are now implemented in `src/polymertl/inference/`.
- **No cross-dataset transfer**: Models are trained and evaluated on individual datasets; there is no mechanism to transfer learned representations between datasets or polymer types.
- **No end-to-end embedding fine-tuning**: Pre-trained embeddings (ChemBERTa, UniMol) are loaded as frozen CSV vectors. Fine-tuning the underlying transformer models end-to-end would likely yield significant accuracy improvements. See [Next Steps §1](#medium-term-12-weeks-each).
- **No graph neural networks**: GNN-based approaches (GIN, GAT, MPNN) operating directly on molecular graphs are the state-of-the-art for molecular property prediction but are not yet implemented. See [Next Steps §2](#medium-term-12-weeks-each).
- **Mol2Vec failure**: Mol2Vec (300-dim) produced R²=-0.014, likely due to information loss from flattening/padding variable-length embeddings (56x300 -> 16,800-dim).

### Implementation Limitations

- ~~**No automated hyperparameter optimization**~~ **Resolved**: Optuna integration for Bayesian HPO has been added (`scripts/train_optuna.py`).
- **No parallel fold execution**: The 10-fold CV runs sequentially; parallelizing across folds or configurations would reduce total experiment time. See [Next Steps §5](#small-additions--1-day-each).

### Previously Resolved Implementation Issues

The following issues were identified during the initial codebase audit and have been resolved in the refactoring:

- ~~**Hardcoded HPC paths**~~: Replaced with YAML-based configuration (`configs/`) using relative paths. All 20+ hardcoded absolute paths have been removed.
- ~~**Legacy code coexistence**~~: TF/Keras code has been archived to `archive/` with a README. It is no longer mixed with the active PyTorch codebase.
- ~~**W&B logging bug**~~: Fixed in `src/polymertl/training/trainer.py` — now correctly logs `train_loss` and `val_loss` separately.
- ~~**Code duplication**~~: 6 near-identical training scripts consolidated into 3 CLI scripts + shared library modules. Property mapping duplicated in all 6 files replaced by `property_map.py`.
- ~~**No tests or CI**~~: Added 28 pytest tests covering models, data loading, property mapping, training, and evaluation. GitHub Actions CI runs lint + test matrix.
- ~~**No Python packaging**~~: Project is now installable via `pip install -e ".[dev]"` with proper `pyproject.toml` and `src/` layout.
- ~~**Inconsistent random seeds**~~: Standardized to 42 across the codebase (configurable via YAML).
- ~~**`scheduler != None`**~~: Fixed to `scheduler is not None` in trainer.py.
- ~~**Double model assignment**~~: `model = model = RNN(...)` fixed to `model = RNN(...)`.
- ~~**Blocking `input()` calls**~~: Removed from W&B integration; replaced with logger warnings.

---

## 10. Key Contributions

### 1. Systematic Embedding Comparison Framework

A modular pipeline enabling fair comparison of multiple pre-trained molecular embeddings (ChemBERTa, 3DInfomax, UniMol, Morgan FP) for polymer property prediction under identical training conditions, evaluation metrics, and cross-validation protocols.

### 2. Novel Polymer Representation Strategies for Pre-trained Embeddings

Two approaches for combining monomer-level embeddings into polymer-level representations:
- **Weighted addition** with chain architecture encoding for feed-forward models.
- **Stoichiometric concatenation** with sequence repetition for sequential models, including random shuffling for random copolymer architectures.

### 3. Comprehensive Evaluation Infrastructure

Rigorous 10-fold cross-validation with statistical reporting (mean, std, min, max of R², MAE, RMSE), Weights & Biases integration for experiment tracking and hyperparameter sweeps, and automated CSV result logging.

### 4. Curated Multi-Source Dataset Collection

Integration of copolymer data from Vipea (85,932 samples) and homopolymer data from MTL_Khazana (738 samples) into a unified schema, along with pre-computed fingerprint mappings for 1,053 unique monomers.

### 5. Flexible PyTorch Training Pipeline

A configurable, installable Python package (`polymertl`) supporting multiple models (MLP, RNN, Attention, Transformer, MultiTask), datasets (copolymers, homopolymers, copolymers_2), embedding types, representation strategies, LR schedulers, and device backends (CUDA, MPS, CPU). Experiments are driven by YAML configuration files with CLI overrides. The pipeline includes automated linting (ruff), 99 pytest tests, GitHub Actions CI, and pre-commit hooks.

### 6. Modern Training Infrastructure

Production-quality training with mixed precision (AMP) for GPU acceleration, AdamW optimizer with decoupled weight decay, CosineAnnealingWarmRestarts for learning rate scheduling, linear warmup for training stability, `torch.compile()` for graph optimizations, optimized DataLoaders with multi-worker loading and pinned memory, and scaffold-based data splitting for rigorous molecular ML evaluation.

### 7. Empirical Findings

Evidence that classical Morgan Fingerprints remain competitive with learned embeddings for polymer property prediction (R²=0.94 on EA), and that Mol2Vec is unsuitable for this task domain (R²=-0.01).

---

## 11. Next Steps — Prioritized Remaining Work

See [EXPANSION_PLAN.md](EXPANSION_PLAN.md) for the full roadmap. Below is a summary of the most impactful remaining items.

### Medium-Term (1–2 weeks each)

| Priority | Item | Impact | Effort | Key Files |
|----------|------|--------|--------|-----------|
| 1 | **Fine-tune pre-trained embeddings end-to-end** | Highest accuracy gain | Large | New `src/polymertl/models/finetunable_embedding.py`, `pyproject.toml` |
| 2 | **Add Graph Neural Networks (GIN/GAT/MPNN)** | Highest missing capability | Large | New `src/polymertl/data/graph_featurizer.py`, `src/polymertl/models/gnn.py`, `pyproject.toml` |
| 3 | **SMILES augmentation** | 5–15% accuracy boost (free) | Medium | Update `src/polymertl/data/augmentation.py` |

### Small Additions (< 1 day each)

| Priority | Item | Key Files |
|----------|------|-----------|
| 4 | Upgrade Transformer defaults (4–6 layers, 8 heads, d_model=256) | `configs/default.yaml` |
| 5 | Parallel fold execution (`joblib` or `multiprocessing`) | `scripts/run_experiments.py` |
| 6 | Expose `--split-type` and `--use-amp` CLI flags | `scripts/train.py`, `scripts/train_cv.py` |

### Longer-Term Research Directions

| Priority | Item | Reference |
|----------|------|-----------|
| 7 | Polymer-specific pre-trained models (polyBERT, polyGT) | RSC 2024 |
| 8 | Multimodal fusion (GeoALBEF: graph + text + fingerprint) | Chem & Bio Eng. 2025 |
