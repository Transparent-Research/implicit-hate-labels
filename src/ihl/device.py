"""Pick the compute device once, so every experiment runs on GPU when there is one and on CPU when not.

Order: the IHL_DEVICE environment variable if set (cpu, cuda, cuda:1, mps), else CUDA, else Apple MPS,
else CPU. Results are reported with the device they ran on (`describe()`), since GPU kernels are not
bit-identical to CPU ones.
"""

import os
import random

import numpy as np
import torch


def pick_device() -> torch.device:
    forced = os.environ.get("IHL_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_dtype(device: torch.device) -> torch.dtype | None:
    """bf16 for mixed precision where the hardware supports it, else None (train in fp32)."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def describe(device: torch.device) -> dict:
    """What to record next to each result."""
    info = {"device": str(device), "torch": torch.__version__}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    return info
