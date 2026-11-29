"""Reproducibility, hardware device selection, and parameter counting utilities."""

import random
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Enforce deterministic cuDNN kernels (trades a little speed for repeatability)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return CUDA GPU device if available and preferred, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def print_device_info() -> torch.device:
    """Print PyTorch version and active compute device details, returning the device."""
    device = get_device()
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if device.type == "cuda":
        print(f"GPU device      : {torch.cuda.get_device_name(0)}")
    else:
        print("Compute device  : CPU")
    return device


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count the number of parameters in a PyTorch model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())
