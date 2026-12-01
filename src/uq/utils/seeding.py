"""Reproducibility helpers: one seed, applied to every source of randomness.

Training uses three generators (Python's ``random``, NumPy and PyTorch), plus the
CUDA generators when a GPU is present. Seeding only one of them produces runs
that look reproducible until a data loader shuffles differently, so the project
seeds all of them in one place.

Seeding is not enough on a GPU. cuDNN picks convolution algorithms by timing
them, and some of those algorithms add in an order that changes between runs, so
two runs with the same seed drift apart around the fourth decimal. That is small
but not harmless: a table regenerated on another machine would not match the one
in the thesis, and the difference would look like a bug. Deterministic kernels
cost some speed and buy numbers that can be checked.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

# cuBLAS only guarantees a deterministic matrix product with a fixed workspace.
# The value is read when the library is first used, which happens after this
# module is imported but before any training step.
_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every GPU) with ``seed``.

    Parameters
    ----------
    seed:
        Non-negative integer recorded with every result.
    deterministic:
        Also force deterministic CUDA kernels. Two runs with the same seed have
        to produce the same numbers, or no table is verifiable. Turning it off
        is faster and is only justified for a throwaway experiment.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _set_deterministic(deterministic)


def _set_deterministic(enabled: bool) -> None:
    """Turn deterministic kernels on or off, cuBLAS workspace included."""
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", _CUBLAS_WORKSPACE_CONFIG)
    torch.use_deterministic_algorithms(enabled)
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = False
