# PolymerTL: Expansion Plan Documentation

## Table of Contents

1. [Research Gaps and Open Questions](#1-research-gaps-and-open-questions)
2. [Proposed Enhancements or New Features](#2-proposed-enhancements-or-new-features)
3. [Technical Roadmap](#3-technical-roadmap)
4. [Methodological Improvements](#4-methodological-improvements)
5. [Validation Strategy](#5-validation-strategy)
6. [Risks and Mitigation Strategies](#6-risks-and-mitigation-strategies)
7. [Timeline and Milestones](#7-timeline-and-milestones)

---

## 1. Research Gaps and Open Questions

### Embedding Quality vs. Property Prediction Performance

- Which molecular features captured by different pre-trained models (2D topology via ChemBERTa, 3D geometry via 3DInfomax, unified representation via UniMol) are most informative for which polymer properties?
- Is there a consistently best embedding across all properties, or does the optimal choice depend on the target property?
- How much does pre-training actually help? What is the performance gap between pre-trained embeddings and random vectors of the same dimensionality?

### Representation Strategy Impact

- The weighted addition approach discards sequence/ordering information, while concatenation preserves it at higher computational cost. What is the quantitative performance difference between these strategies for the same embedding?
- Is there a middle-ground representation that captures both compositional and structural information efficiently (e.g., attention-based combination)?

### Small Dataset Regime

- Copolymers_2 has only 411 samples and Homopolymers has 738 samples. How do different embeddings and models compare in this low-data regime?
- Can pre-trained embeddings provide proportionally more benefit with less training data (the core transfer learning hypothesis)?

### Chain Architecture Encoding

- Currently, chain architecture is either one-hot encoded (weighted addition) or handled by sequence ordering/shuffling (concatenation). Are these encodings sufficient to capture architectural effects on properties?
- How much do property values vary across chain architectures for the same monomer pair and composition?

### Embedding Dimensionality Mismatch

- ChemBERTa (768), Morgan FP (1024), 3DInfomax (variable), and UniMol (variable) all have different dimensionalities. Does this affect comparison fairness?
- Would dimensionality reduction (PCA) or alignment techniques improve cross-embedding comparisons?

### Cross-Dataset Generalization

- Can a model trained on Vipea copolymers generalize to Copolymers_2? Can homopolymer-trained models inform copolymer prediction?
- Is there domain shift between datasets from different sources (Aldeghi & Coley vs. MTL_Khazana vs. JACS)?

### Unexplored Properties and Data

- The collected datasets include Tg (glass transition temperature, 131 samples), gas permeability (776 samples), and other properties from NIMS and PolymerGasMembraneML that remain untapped.
- The root README references additional datasets (JACS alternating copolymers 6,345 samples, diblock copolymers, fullerene datasets) that are listed but not yet integrated into the pipeline.

### Uncertainty and Interpretability

- How confident are model predictions? Can ensemble methods, MC Dropout, or evidential deep learning provide reliable uncertainty estimates?
- Which molecular substructures or embedding dimensions are most influential for each predicted property? Can attention mechanisms or SHAP values provide interpretable insights for materials scientists?

---

## 2. Proposed Enhancements or New Features

### New Model Architectures

**Attention-Based Models** — COMPLETED
- ~~Add self-attention or cross-attention mechanisms over monomer embedding sequences.~~ Done: `src/polymertl/models/attention.py` implements scaled dot-product attention with learned Q/K/V projections and mean pooling.

**Graph Neural Networks (GNNs)** — REMAINING (see [Prioritized Remaining Work §2](#2-graph-neural-networks-highest-missing-capability))
- Represent polymers as molecular graphs and use GCN, GAT, GIN, or MPNN architectures directly on polymer structures rather than pre-computed embeddings.
- Leverage libraries like PyTorch Geometric or DGL.
- This is the most impactful missing capability — GNNs are the dominant paradigm for molecular property prediction (2023-2026).

**Multi-Task Learning (MTL)** — COMPLETED
- ~~Predict all 4 properties simultaneously with shared representations and task-specific heads.~~ Done: `src/polymertl/models/multitask.py` implements shared backbone with property selector concatenation at configurable layer.

**Transformer Encoder** — COMPLETED
- ~~Replace the bidirectional LSTM with a transformer encoder.~~ Done: `src/polymertl/models/transformer.py` with sinusoidal positional encoding, configurable layers/heads/feedforward dimensions.

### Embedding Improvements

**Fine-Tuning Pre-trained Models** — REMAINING (see [Prioritized Remaining Work §1](#1-fine-tune-pre-trained-embeddings-end-to-end-highest-accuracy-impact))
- Instead of frozen embeddings, fine-tune ChemBERTa or UniMol end-to-end on polymer property prediction.
- Requires loading the full pre-trained model rather than just pre-computed vectors.
- Load `seyonec/ChemBERTa-zinc-base-v1` from HuggingFace, attach a regression head, optionally freeze early layers, and fine-tune with discriminative learning rates.

**Ensemble Embeddings**
- Concatenate or fuse multiple embedding types (e.g., ChemBERTa + Morgan FP) to capture complementary chemical features.
- Explore learned fusion (gating mechanism) vs. simple concatenation.

**Polymer-Specific Pre-training** — REMAINING (see [Prioritized Remaining Work §7](#7-polymer-specific-pre-trained-models))
- Replace small-molecule ChemBERTa with polymer-native models: **polyBERT** (pre-trained on ~80M polymer SMILES) or **polyGT** (generative transformer decoder, 2026).
- Could capture polymer-specific chemical patterns not present in small molecule pre-training data.

**Multimodal Fusion** — REMAINING (see [Prioritized Remaining Work §8](#8-multimodal-fusion))
- Combine graph + text + fingerprint features using "Align before Fuse" architectures.
- **GeoALBEF** reduced RMSE by 8.6% on polymer property prediction by fusing polymer graph and text modalities.

**3DInfomax Coverage Fix**
- Since 3DInfomax covers only 694 of 1,053 monomers, either:
  - Generate embeddings for the missing 359 monomers using the 3DInfomax model (stored in `data/embeddings/`).
  - Replace with a full-coverage 3D-aware embedding model.
  - Train a mapping network from Morgan FP to 3DInfomax space for missing monomers.

### Data Expansion

**Additional Properties**
- Integrate Tg (glass transition temperature) from MTL_Khazana (131 samples).
- Integrate gas permeability from PolymerGasMembraneML (776 samples).
- Incorporate the JACS alternating copolymer dataset (6,345 samples).

**Data Augmentation** — PARTIALLY COMPLETED
- ~~Embedding perturbation: add small Gaussian noise to embeddings during training as a regularization technique.~~ Done: `NoisyPolymerDataset` in `src/polymertl/data/augmentation.py`.
- SMILES augmentation: generate multiple valid SMILES for the same molecule via RDKit `Chem.MolToSmiles(mol, doRandom=True)` — free 5–15% accuracy boost. See [Prioritized Remaining Work §3](#3-smiles-augmentation).
- Composition interpolation: generate synthetic copolymer samples at intermediate stoichiometric ratios.

### Pipeline Improvements

**Configuration Management** — COMPLETED
- ~~Replace hardcoded parameters with YAML/JSON configuration files for experiment definitions.~~ Done: `configs/default.yaml`, `configs/rnn_copolymers.yaml`, `configs/mlp_copolymers.yaml`, `configs/sweep.yaml`.
- ~~Support experiment inheritance (base config + overrides).~~ Done: CLI arguments override YAML config values.

**Automated Hyperparameter Optimization** — COMPLETED
- ~~Integrate Optuna or Ray Tune for Bayesian optimization.~~ Done: `src/polymertl/integrations/optuna_hpo.py` with TPE sampler, configurable search spaces, and pruning. CLI: `scripts/train_optuna.py`.

**Unified CLI** — COMPLETED
- ~~Single command-line entry point for all experiment types.~~ Done: `scripts/train.py` (single run), `scripts/train_cv.py` (k-fold CV), `scripts/train_sweep.py` (W&B sweep).
- Example: `python scripts/train.py --config configs/rnn_copolymers.yaml --embedding chemberta --prop ea`

**Reproducibility**
- Containerization (Docker) for full environment reproducibility.
- Automated result collection and comparison table generation.
- Git commit hash logging with each experiment run.

**Bug Fixes** — COMPLETED
- ~~Fix W&B logging bug~~ — Fixed in `src/polymertl/training/trainer.py`: now correctly logs `train_loss` and `val_loss`.
- ~~Remove hardcoded HPC paths~~ — All 20+ absolute paths replaced with YAML-configured relative paths.
- ~~Fix double model assignment (`model = model = RNN(...)`)~~ — Fixed in `cross_validation.py`.
- ~~Fix `scheduler != None`~~ — Changed to `scheduler is not None` in `trainer.py`.
- ~~Remove blocking `input()` calls~~ — Replaced with logger warnings in `wandb_utils.py`.

### Output and Analysis

**Uncertainty Quantification** — PARTIALLY COMPLETED
- ~~Ensemble predictions from multiple model initializations.~~ Done: `src/polymertl/inference/ensemble.py`.
- ~~MC Dropout: enable dropout at inference time and sample multiple predictions.~~ Done: `src/polymertl/inference/mc_dropout.py` (configurable n_forward_passes, default 30).
- Evidential regression: output distribution parameters instead of point estimates. **Remaining.**

**Interpretability**
- SHAP (SHapley Additive exPlanations) values for feature importance analysis.
- Attention weight visualization for attention-based models.
- Integrated gradients for embedding dimension importance.

**Automated Reporting**
- Generate comparison tables (LaTeX/HTML) across all embedding-property-model combinations.
- Automated parity plot generation with confidence intervals.

---

## Prioritized Remaining Work

### Medium-Term (1–2 weeks each)

#### 1. Fine-Tune Pre-trained Embeddings End-to-End (HIGHEST ACCURACY IMPACT)

Currently embeddings are frozen CSV files. Loading the actual HuggingFace ChemBERTa/UniMol models and training them jointly with the prediction head would be the single biggest accuracy improvement.

- **Requires**: New embedding module wrapping the `transformers` library, gradient flow through the embedding model, lower learning rate for pretrained weights vs. head (discriminative fine-tuning).
- **Files**: New `src/polymertl/models/finetunable_embedding.py`, update `pyproject.toml` to add `transformers` dependency.
- **Approach**: Load `seyonec/ChemBERTa-zinc-base-v1` from HuggingFace, attach a regression head, freeze early layers optionally, and fine-tune on polymer property prediction.

#### 2. Graph Neural Networks (HIGHEST MISSING CAPABILITY)

GNNs are the dominant paradigm for molecular property prediction (2023–2026). They operate directly on molecular graphs instead of fixed embeddings.

- **Requires**: PyTorch Geometric dependency, new graph featurizer (SMILES → atom/bond graphs), new GNN model (GIN or GAT), new DataLoader for graph batches.
- **Files**: New `src/polymertl/data/graph_featurizer.py`, new `src/polymertl/models/gnn.py`, update `pyproject.toml`.
- **Key architectures**: GIN (Graph Isomorphism Network), GAT (Graph Attention Network), MPNN (Message Passing Neural Network), SchNet/DimeNet (3D-aware).
- **Libraries**: PyTorch Geometric (`torch_geometric`) or DGL.
- **References**: [Polymer GNN for multitask property learning (npj Comp. Mat.)](https://www.nature.com/articles/s41524-023-01034-3), [GNN for polymer characterization (JCIM 2025)](https://pubs.acs.org/doi/10.1021/acs.jcim.5c02421).

#### 3. SMILES Augmentation

Randomized SMILES enumeration generates multiple valid SMILES for the same molecule — a free 5–15% accuracy improvement.

- **Requires**: RDKit `Chem.MolToSmiles(mol, doRandom=True)` in the data pipeline.
- **Files**: Update `src/polymertl/data/augmentation.py`.
- **Approach**: For each monomer, generate N random SMILES variants during training, re-compute embeddings on the fly or pre-compute augmented embedding tables.

### Small Additions (< 1 day each)

#### 4. Upgrade Transformer Defaults

The current Transformer is small (2 layers, 4 heads, d_model=128). Increasing to 4–6 layers, 8 heads, d_model=256 would better leverage the architecture.

- **File**: `configs/default.yaml` — update the `transformer` section.

#### 5. Parallel Fold Execution

The 320 sequential training runs (32 configs × 10 folds) could be parallelized with `torch.multiprocessing` or `joblib`.

- **File**: `scripts/run_experiments.py`.
- **Approach**: Use `joblib.Parallel` or `multiprocessing.Pool` to run independent folds concurrently.

#### 6. Expose `split_type` and `use_amp` via CLI

The scaffold split and AMP parameters are wired in the library code but not yet exposed as CLI arguments in the training scripts.

- **Files**: `scripts/train.py`, `scripts/train_cv.py` — add `--split-type` and `--use-amp` argparse flags.

### Longer-Term Research Directions

#### 7. Polymer-Specific Pre-trained Models

Replace small-molecule ChemBERTa with polymer-native models like **polyBERT** (pre-trained on ~80M polymer SMILES strings) or **polyGT** (generative transformer decoder for polymer informatics, 2026).

- **Reference**: [Self-supervised GNNs for polymer property prediction (RSC 2024)](https://pubs.rsc.org/en/content/articlehtml/2024/me/d4me00088a).

#### 8. Multimodal Fusion

Combine graph + text + fingerprint features. **GeoALBEF** ("Align before Fuse") reduced RMSE by 8.6% on polymer property prediction.

- **Reference**: [Multimodal modeling for polymer property prediction (Chem & Bio Eng. 2025)](https://pubs.acs.org/doi/10.1021/cbe.5c00057).

---

## 3. Technical Roadmap

### Phase 1: Consolidation and Bug Fixes — COMPLETED

**Goal**: Clean, portable, testable codebase.

- [x] Fix W&B logging bug in training loop (now correctly logs `train_loss` and `val_loss`).
- [x] Replace all hardcoded absolute HPC paths with YAML configuration files.
- [x] Archive legacy TF/Keras pipeline to `archive/` directory with documentation.
- [x] Create installable Python package (`src/polymertl/`) with proper `__init__.py` files.
- [x] Create YAML-based configuration system (`configs/`) with CLI overrides.
- [x] Write 28 pytest tests covering models, data loading, property mapping, training, and evaluation.
- [x] Add GitHub Actions CI, ruff linting, pre-commit hooks.
- [x] Consolidate 6 duplicate training scripts into 3 CLI scripts + shared library.
- [x] Fix all identified bugs (double assignment, `!= None`, blocking `input()`, unused imports).
- [x] Rewrite README with installation, quick start, and project structure.
- [ ] Document existing results from W&B dashboards and CSV outputs (remaining).

### Phase 2: Extended Evaluation

**Goal**: Comprehensive baseline results with statistical analysis.

- Execute full 10-fold CV grid search for all 32 configurations (4 embeddings x 4 properties x 2 models) on both Vipea copolymers and Copolymers_2.
- Add homopolymer experiments (738 samples, 2 properties, 4 embeddings, 2 models = 16 configurations).
- Implement and evaluate ensemble embeddings (concatenation of multiple embedding types).
- Add statistical significance tests (paired t-tests or Wilcoxon signed-rank tests) between embedding/model comparisons.
- Produce comprehensive comparison tables and figures.

### Phase 3: Advanced Architectures — PARTIALLY COMPLETED

**Goal**: New architecture implementations with comparative evaluation.

- [x] Implement attention-based polymer representation model (single-head attention over monomer sequences).
- [x] Implement multi-task learning framework in PyTorch (shared backbone, task-specific heads for EA, IP, OS, OG).
- [x] Implement Transformer encoder model with positional encoding.
- [ ] Explore GNN-based approaches using molecular graph representations (PyTorch Geometric). **Remaining — highest priority.**
- [ ] Implement fine-tuning of pre-trained embedding models (ChemBERTa end-to-end). **Remaining — highest accuracy impact.**
- [ ] Evaluate all new architectures on all datasets and compare against Phase 2 baselines.

### Phase 4: Robustness and Deployment — PARTIALLY COMPLETED

**Goal**: Production-ready pipeline with generalization guarantees.

- [x] Implement uncertainty quantification (ensemble + MC Dropout).
- [x] Implement statistical significance tests (Wilcoxon signed-rank, paired t-test).
- [x] Implement scaffold-based data splitting for rigorous molecular ML evaluation.
- [x] Add mixed precision training, optimized DataLoaders, torch.compile, AdamW.
- [ ] Extend to additional polymer properties (Tg, gas permeability).
- [ ] Cross-dataset validation experiments (train on Vipea, test on Copolymers_2 and vice versa).
- [ ] Interpretability analysis (SHAP values, attention visualization).
- [ ] Develop a web interface or REST API for polymer property prediction.
- [ ] Prepare and submit publication manuscript.
- [ ] Open-source release with comprehensive documentation.

---

## 4. Methodological Improvements

### Cross-Validation Rigor — MOSTLY COMPLETED

- **Nested cross-validation**: Consider implementing nested CV (outer loop for testing, inner loop for validation/early stopping) instead of the current single held-out test set + 10-fold on training.
- ~~**Consistent random seeds**~~ Done: standardized to 42 across the codebase, configurable via YAML config.
- ~~**Stratified splitting**~~ Done: `StratifiedKFold` with quantile-based binning via `--stratified` flag in `train_cv.py`.

### Data Preprocessing — MOSTLY COMPLETED

- ~~**Feature normalization**~~ Done: `StandardScaler` and `MinMaxScaler` wrappers in `src/polymertl/data/scaling.py`, applied per-fold to prevent data leakage.
- **3DInfomax coverage**: Handle the gap systematically — either impute missing embeddings, train a mapping model from Morgan FP to 3DInfomax space, or consistently restrict all embedding comparisons to the 694-monomer intersection.

### Polymer Representation

- **Learned combination**: Instead of fixed weighted addition or concatenation, use an attention mechanism to learn how to combine monomer embeddings based on the prediction task.
- **Adaptive sequence length**: The fixed sequence length of 100 repetitions is arbitrary. Investigate sensitivity to this hyperparameter and consider adaptive lengths based on polymer size.
- **Homopolymer consistency**: For homopolymers, consider repeating the single monomer embedding to match the copolymer representation format for architectural consistency.

### Training Improvements — MOSTLY COMPLETED

- ~~**Checkpoint metric**: Save best model based on validation R².~~ Done: `checkpoint_metric: val_r2` or `val_loss` configurable. R² computed efficiently from accumulated validation predictions (no redundant forward pass).
- ~~**Learning rate warmup**: Add warmup for transformer-based models.~~ Done: `LinearWarmupScheduler` with default 5 warmup epochs.
- ~~**Gradient clipping**: Implement gradient clipping for RNN stability.~~ Done: `max_grad_norm` parameter with proper AMP-compatible `scaler.unscale_()` before clipping.
- ~~**Alternative losses**: Explore Huber loss for robustness to outliers.~~ Done: MSE, Huber, and L1 loss functions via `build_loss_fn()`.
- ~~**Dropout**: Add dropout layers to the MLP.~~ Done: Configurable `dropout_rate` in MLP, Attention, and Transformer models.
- **AdamW optimizer**: Switched from Adam to AdamW with decoupled weight decay — the modern standard for deep learning.
- **CosineAnnealingWarmRestarts**: New default scheduler allowing escape from local minima via periodic LR restarts.
- **Mixed precision (AMP)**: Auto-enabled on CUDA GPUs for 1.5–5x training speedup.
- **torch.compile()**: Graph-level model optimization for PyTorch 2.0+.
- **Optimized DataLoaders**: Multi-worker loading (num_workers=4), pinned memory, persistent workers.
- **Scaffold splitting**: Bemis-Murcko scaffold-based train/test splitting for molecular ML evaluation rigor.

### Evaluation Improvements

- **Per-property analysis**: Break down results by chain architecture (alternating, block, random) and stoichiometric ratio (1:1, 1:2, 2:1) to understand where models succeed or fail.
- **Learning curves**: Plot performance vs. training set size to assess data efficiency of different embeddings.
- **Inference time benchmarking**: Compare computational cost of different embedding-model combinations for practical deployment considerations.
- **Error analysis**: Identify systematic prediction errors (e.g., consistently under/overestimating for certain monomer types or property ranges).

---

## 5. Validation Strategy

### Internal Validation (Within-Dataset)

- Maintain the 10-fold cross-validation framework with held-out test set.
- Add bootstrapped confidence intervals (1000 bootstrap samples) for all reported metrics.
- Implement paired statistical tests:
  - **Wilcoxon signed-rank test**: For comparing two embeddings/models across folds (non-parametric).
  - **Corrected repeated k-fold t-test**: Accounts for non-independence of CV fold results.
- Report p-values for all pairwise comparisons to determine statistical significance.

### External Validation (Cross-Dataset)

- **Cross-source transfer**: Train on Vipea copolymers, test on Copolymers_2 (and vice versa) to assess generalization across data sources.
- **Cross-type transfer**: Train on copolymers, test on homopolymers (using shared monomers as a bridge) to assess cross-polymer-type generalization.
- **Baseline comparison**: Compare against published results from Aldeghi & Coley (Copolymer Informatics paper) and other cited works to contextualize performance.

### Ablation Studies

- **Embedding ablation**: Compare each pre-trained embedding against random embeddings of the same dimensionality to quantify the benefit of pre-training.
- **Architecture ablation**: Systematically vary MLP depth (3, 5, 7, 9, 11 layers), hidden dimension (128, 256, 512, 1024), and RNN hidden size (32, 64, 128, 256) to understand architecture sensitivity.
- **Representation ablation**: Compare weighted addition vs. concatenation for the same embedding and model to isolate the effect of representation strategy.
- **Chain architecture ablation**: Train/test on individual chain architectures vs. mixed to assess the impact of architectural diversity.
- **Repetition length ablation**: Vary sequence length (1, 10, 50, 100, 200, 400) for the concatenation strategy to find the optimal trade-off between expressiveness and computation.

### Reproducibility Validation

- Run identical experiments with at least 3 different random seeds and report seed-dependent variance.
- Verify that results are consistent across hardware platforms (CUDA GPU, Apple MPS, CPU).
- Document exact software versions, random seeds, and data splits for every reported result.
- Store model checkpoints and full experiment configurations alongside results.

### Sanity Checks

- Verify that all models outperform trivial baselines:
  - Mean prediction baseline (predict dataset mean for all samples).
  - Linear regression on raw fingerprints/embeddings.
- Check for data leakage: ensure no monomer pair appears in both training and test sets within the same fold.
- Verify that 10-fold CV results are consistent with single hold-out results.
- Confirm that early stopping is not terminating too early or too late by analyzing training curves.

---

## 6. Risks and Mitigation Strategies

### Overfitting on Small Datasets

**Risk**: Copolymers_2 (411 samples) and Homopolymers (738 samples) are small. Deep models (9-layer MLP, 2-layer BiLSTM) are prone to overfitting with limited training data.

**Mitigation** (partially implemented):
- ~~Implement dropout~~ Done: Configurable `dropout_rate` in MLP, Attention, and Transformer models.
- ~~Use stronger regularization~~ Done: AdamW with decoupled weight decay.
- Reduce model capacity for small datasets (fewer layers, smaller hidden dimensions).
- ~~Apply data augmentation (embedding perturbation)~~ Done: `NoisyPolymerDataset` for Gaussian noise injection. SMILES enumeration remains future work.
- Use leave-one-out or 5-fold CV instead of 10-fold for very small datasets.

### Embedding Coverage Inconsistency

**Risk**: 3DInfomax covers only 694 of 1,053 monomers (65.9%). Experiments using different embeddings operate on different data subsets, making comparisons unfair.

**Mitigation**:
- For fair comparison, restrict all experiments to the 694-monomer intersection when comparing embeddings.
- Report results both on the full set (where available) and the intersection.
- Long-term: generate 3DInfomax embeddings for the missing 359 monomers using the stored model in `data/embeddings/`.

### Hardcoded Infrastructure Dependencies — RESOLVED

**Risk**: Training scripts reference absolute paths on the Unity HPC cluster. This makes the pipeline non-portable and breaks when paths change.

**Resolution**: All hardcoded paths have been replaced with YAML configuration files (`configs/`) using relative paths. CLI arguments can override any config value. Remaining mitigation:
- Containerize the environment with Docker for full portability.

### Reproducibility Challenges — PARTIALLY RESOLVED

**Risk**: Multiple training scripts with slightly different configurations and random seeds exist. Some experiments were run interactively in notebooks; others via W&B sweeps. Results may not be fully reproducible.

**Resolution**: Consolidated into 3 canonical CLI scripts with standardized seed (42), YAML-based versioned configurations, and consistent training logic. Remaining mitigation:
- Record all experiment metadata (git commit hash, config, seeds, hardware).
- Automated result collection across runs.

### Legacy Code Rot — RESOLVED

**Risk**: TF/Keras pipeline coexists with PyTorch pipeline but is unmaintained. The `train_mul.py` has multitask learning concepts not yet ported to PyTorch.

**Resolution**: Legacy TF/Keras code has been archived to `archive/` with a README documenting what each file contained. The active codebase is now pure PyTorch. Remaining opportunity:
- Port valuable TF/Keras features (multitask learning, Hyperband tuning) to PyTorch as part of Phase 3.

### W&B Logging Errors — RESOLVED

**Risk**: The logging bug in the original `mlp.py` and `rnn.py` means historical W&B runs have incorrect training curves, potentially leading to incorrect conclusions about training dynamics.

**Resolution**: Bug fixed in `src/polymertl/training/trainer.py` — now correctly logs `{"train_loss": train_loss, "val_loss": val_loss}`. Remaining:
- Re-run critical experiments to generate corrected W&B logs.
- Consider adding a test that verifies logged metrics match computed values.

### Scalability for Expanded Experiments

**Risk**: Adding more embeddings, properties, models, and datasets creates a combinatorial explosion of experiment configurations.

**Mitigation**:
- Implement automated experiment orchestration (SLURM job arrays for batch submission).
- Prioritize experiments based on preliminary results (e.g., skip poorly performing embeddings early).
- Use aggressive early stopping to reduce compute waste.
- Integrate Optuna/Ray Tune with pruning to avoid exhaustive grid search.

### Negative Results with Advanced Architectures

**Risk**: Attention mechanisms and GNNs may not outperform the simpler MLP/RNN baselines, especially given relatively small dataset sizes and already-strong baselines (R²=0.94).

**Mitigation**:
- Set clear success criteria before implementing new architectures (e.g., >0.5% R² improvement on at least 2 properties).
- Start with lightweight modifications (single-head attention) before complex architectures (full transformer, GNN).
- Compare against established baselines systematically with statistical tests.
- Even negative results are publishable if the analysis is thorough.

---

## 7. Timeline and Milestones

### Milestone 1: Code Quality and Bug Fixes (Weeks 1-2) — COMPLETED

**Deliverable**: Clean, portable, testable codebase.

| Task | Priority | Status |
|------|----------|--------|
| Fix W&B logging bug in training loop | Critical | Done |
| Remove hardcoded HPC paths; implement YAML configs | Critical | Done |
| Create installable Python package (`src/polymertl/`) | High | Done |
| Write unit tests (28 tests covering models, data, training) | High | Done |
| Archive legacy TF/Keras code to `archive/` | Medium | Done |
| Add CI (GitHub Actions), linting (ruff), pre-commit hooks | High | Done |
| Consolidate 6 training scripts into 3 CLI + shared library | High | Done |
| Fix all identified bugs (double assignment, `!= None`, etc.) | High | Done |
| Document existing W&B results and export key metrics | Medium | Remaining |

### Milestone 2: Complete Baseline Evaluation (Weeks 3-5)

**Deliverable**: Comprehensive baseline results with statistical analysis.

| Task | Priority |
|------|----------|
| Full 32-config grid search on Vipea copolymers (10-fold CV) | Critical |
| Full grid search on Copolymers_2 | Critical |
| Homopolymer experiments (16 configs) | High |
| Statistical significance tests between all pairs | High |
| Comparison tables and parity plot figures | High |
| Ablation: random embeddings baseline | Medium |

### Milestone 3: Ensemble Embeddings and Representation Studies (Weeks 6-8)

**Deliverable**: Analysis of embedding combinations and representation strategies.

| Task | Priority |
|------|----------|
| Implement ensemble embedding strategy (concatenation of types) | High |
| Compare weighted addition vs. concatenation for same embedding | High |
| Sequence length sensitivity analysis (1, 50, 100, 200, 400) | Medium |
| Architecture ablation (depth, width sweeps) | Medium |
| Learning curves (performance vs. training set size) | Medium |

### Milestone 4: Advanced Architectures (Weeks 9-13) — PARTIALLY COMPLETED

**Deliverable**: New model implementations with comparative evaluation.

| Task | Priority | Status |
|------|----------|--------|
| Implement attention-based polymer representation model | High | Done |
| Implement multi-task learning framework (shared backbone) | High | Done |
| Implement Transformer encoder model | High | Done |
| Evaluate new architectures on all datasets | High | Remaining |
| Explore GNN approach with PyTorch Geometric | Medium | Remaining |
| Implement ChemBERTa fine-tuning pipeline | Medium | Remaining |
| Statistical comparison against Milestone 2 baselines | High | Remaining |

### Milestone 5: Robustness and Generalization (Weeks 14-16) — PARTIALLY COMPLETED

**Deliverable**: Generalization analysis and uncertainty-aware predictions.

| Task | Priority | Status |
|------|----------|--------|
| Cross-dataset validation (train Vipea, test Copolymers_2) | High | Remaining |
| Uncertainty quantification (ensemble + MC Dropout) | High | Done |
| Statistical significance tests (Wilcoxon, paired t-test) | High | Done |
| Scaffold-based splitting for rigorous evaluation | High | Done |
| Training performance (AMP, AdamW, warmup, torch.compile) | High | Done |
| SHAP-based interpretability analysis | Medium | Remaining |
| Extend to Tg and gas permeability properties | Medium | Remaining |
| Per-architecture and per-composition error analysis | Medium | Remaining |

### Milestone 6: Paper Writing and Release (Weeks 17-20)

**Deliverable**: Submitted manuscript and public code repository.

| Task | Priority | Status |
|------|----------|--------|
| Compile all results into publication-ready figures/tables | Critical | |
| Write manuscript (target journal TBD) | Critical | |
| Prepare open-source release with documentation | High | Partially done (README, docs, packaging) |
| Create Docker container for reproducibility | Medium | |
| ~~Set up CI/CD for automated testing~~ | ~~Low~~ | Done (GitHub Actions CI) |
