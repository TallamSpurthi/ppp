# Legacy Code Archive

This directory contains the original TensorFlow/Keras pipeline code that has been superseded
by the PyTorch implementation in `src/polymertl/`.

These files are preserved for reference only and are **not imported** by the active codebase.

## Files

- `train.py` — Original entry point with argparse CLI (dispatched to train_rnn or train_mul)
- `train_rnn.py` — TensorFlow/Keras bidirectional LSTM implementation
- `train_mul.py` — TensorFlow/Keras multi-task learning with Hyperband tuning
- `requirements_legacy.txt` — Full conda environment specification for the legacy pipeline
