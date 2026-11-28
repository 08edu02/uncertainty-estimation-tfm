"""Reproducibility helpers: one seed, applied to every source of randomness.

Training uses three generators (Python's ``random``, NumPy and PyTorch), plus the
CUDA generators when a GPU is present. Seeding only one of them produces runs
that look reproducible until a data loader shuffles differently, so the project
seeds all of them in one place.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every GPU) with ``seed``.

    Parameters
    ----------
    seed:
        Non-negative integer recorded with every result.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
