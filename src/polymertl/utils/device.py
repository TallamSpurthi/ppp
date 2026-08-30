"""Device detection utilities."""

import torch


def get_device(gpu_index: int = 0) -> torch.device:
    """Detect the best available compute device.

    Priority: CUDA (with gpu_index) > MPS (Apple Silicon) > CPU.

    Args:
        gpu_index: CUDA GPU index to use when multiple GPUs are available.

    Returns:
        A torch.device for the best available backend.
    """
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_index}")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
