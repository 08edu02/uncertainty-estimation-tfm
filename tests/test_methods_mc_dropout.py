"""Tests for MC Dropout: invariance with no dropout, determinism and extras."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from uq.methods import mc_dropout_output, softmax_output
from uq.metrics import predictive_entropy
from uq.models import MLPConfig, build_mlp


def make_model(dropout: float = 0.2) -> nn.Module:
    return build_mlp(MLPConfig(input_dim=6, hidden_dims=(8,), dropout=dropout))


def make_inputs(n_samples: int = 32, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((n_samples, 6), generator=generator)


def test_zero_dropout_matches_a_single_deterministic_pass() -> None:
    model = make_model(dropout=0.0).eval()
    inputs = make_inputs()
    with torch.no_grad():
        expected = softmax_output(model(inputs).numpy())

    output = mc_dropout_output(model, inputs, n_passes=5)

    assert output.probs == pytest.approx(expected.probs)
    assert output.uncertainty == pytest.approx(expected.uncertainty)
    assert output.extra["mutual_information"] == pytest.approx(0.0, abs=1e-12)
    assert output.extra["disagreement"] == pytest.approx(0.0, abs=1e-12)


def test_the_same_seed_repeats_the_same_output() -> None:
    model = make_model()
    inputs = make_inputs()

    first = mc_dropout_output(model, inputs, n_passes=10, seed=3)
    second = mc_dropout_output(model, inputs, n_passes=10, seed=3)

    assert np.array_equal(first.probs, second.probs)
    assert np.array_equal(first.extra["mutual_information"], second.extra["mutual_information"])


def test_a_different_seed_produces_a_different_average() -> None:
    model = make_model(dropout=0.5)
    inputs = make_inputs()

    first = mc_dropout_output(model, inputs, n_passes=10, seed=0)
    second = mc_dropout_output(model, inputs, n_passes=10, seed=1)

    assert not np.allclose(first.probs, second.probs)


def test_the_previous_mode_is_restored_after_the_call() -> None:
    model = make_model()
    inputs = make_inputs()

    model.train()
    mc_dropout_output(model, inputs, n_passes=2)
    assert model.training is True

    model.eval()
    mc_dropout_output(model, inputs, n_passes=2)
    assert model.training is False
    assert not any(module.training for module in model.modules())


def test_the_extras_describe_the_spread_of_the_passes() -> None:
    model = make_model(dropout=0.3)
    inputs = make_inputs(n_samples=16)

    output = mc_dropout_output(model, inputs, n_passes=8)

    assert output.probs.shape == (16, 2)
    assert output.extra["predictive_entropy"] == pytest.approx(predictive_entropy(output.probs))
    assert np.all(output.extra["mutual_information"] >= 0.0)
    assert np.all(output.extra["mutual_information"] <= output.extra["predictive_entropy"] + 1e-12)
    assert np.all((output.extra["disagreement"] >= 0.0) & (output.extra["disagreement"] <= 1.0))
    for values in output.extra.values():
        assert values.shape == (16,)


def test_a_single_pass_is_allowed() -> None:
    model = make_model()
    inputs = make_inputs(n_samples=4)

    output = mc_dropout_output(model, inputs, n_passes=1)

    assert output.probs.shape == (4, 2)
    assert output.extra["mutual_information"] == pytest.approx(0.0, abs=1e-12)


def test_zero_passes_are_rejected() -> None:
    with pytest.raises(ValueError, match="n_passes must be at least 1"):
        mc_dropout_output(make_model(), make_inputs(), n_passes=0)


def test_a_model_without_dropout_is_rejected() -> None:
    model = nn.Sequential(nn.Linear(6, 2)).eval()

    with pytest.raises(ValueError, match="no dropout module"):
        mc_dropout_output(model, make_inputs(), n_passes=5)


def test_a_non_positive_batch_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        mc_dropout_output(make_model(), make_inputs(), n_passes=2, batch_size=0)
