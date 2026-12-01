"""Tests for the seeding helper, which is what makes a run verifiable."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from uq.utils import seed_everything


def test_the_same_seed_repeats_every_generator() -> None:
    seed_everything(7)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    seed_everything(7)
    second = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    assert first == pytest.approx(second)


def test_a_different_seed_changes_the_sequence() -> None:
    seed_everything(1)
    first = float(np.random.rand())

    seed_everything(2)
    second = float(np.random.rand())

    assert first != second


def test_deterministic_kernels_are_on_by_default() -> None:
    seed_everything(0)

    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_deterministic_kernels_can_be_turned_off_and_back_on() -> None:
    try:
        seed_everything(0, deterministic=False)
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        seed_everything(0)
    assert torch.are_deterministic_algorithms_enabled()


def test_a_negative_seed_is_rejected() -> None:
    with pytest.raises(ValueError, match="seed must be non-negative"):
        seed_everything(-1)
