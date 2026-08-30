# HPC Usage Guide (Unity Cluster)

## Connecting

```bash
ssh unity
ssh gypsum-gpu067
```

## Interactive GPU Session

```bash
srun -c 24 --partition=gypsum-titanx --mem=200G --time=10:00:00 --gres=gpu:1 --pty /bin/bash
```

## Environment Setup

```bash
module load conda
module load cuda/11.3.1
conda activate polymertl

# Or create a new environment:
conda create -n polymertl python=3.11 -y
conda activate polymertl
pip install -e ".[all]"
```

## Running Experiments

```bash
# Single training run
python scripts/train.py --config configs/rnn_copolymers.yaml --embedding chemberta --prop ea

# K-fold cross-validation
python scripts/train_cv.py --config configs/rnn_copolymers.yaml --embedding chemberta --prop ea

# W&B sweep
export WANDB_API_KEY="your-key-here"
python scripts/train_sweep.py --config configs/sweep.yaml
```

## Jupyter Remote Access

```bash
# On the cluster node:
jupyter notebook --ip=0.0.0.0 --port=8884

# On your local machine (new terminal):
ssh user@unity.rc.umass.edu -L 8884:nodeXX:8884

# Then open in browser:
# http://127.0.0.1:8884/
```

## PyTorch GPU Installation

```bash
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 \
    --extra-index-url https://download.pytorch.org/whl/cu113
```

## Useful Commands

```bash
gpustat            # Check GPU usage
module purge       # Unload all modules
echo $PATH         # Show loaded modules
```
