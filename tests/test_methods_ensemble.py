"""Tests for deep ensembles: averaging, no disagreement among twins, clean state."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from uq.methods import ensemble_output, softmax_output
from uq.models import MLPConfig, build_mlp


def make_model(seed: int, dropout: float = 0.2) -> nn.Module:
    torch.manual_seed(seed)
    return build_mlp(MLPConfig(input_dim=6, hidden_dims=(8,), dropout=dropout))


def make_inputs(n_samples: int = 12, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((n_samples, 6), generator=generator)


def test_one_member_reproduces_that_member() -> None:
    model = make_model(seed=0).eval()
    inputs = make_inputs()
    with torch.no_grad():
        expected = softmax_output(model(inputs).numpy())

    output = ensemble_output([model], inputs)

    assert output.probs == pytest.approx(expected.probs)
    assert output.uncertainty == pytest.approx(expected.uncertainty)
    assert output.extra["disagreement"] == pytest.approx(0.0, abs=1e-12)


def test_two_copies_of_the_same_model_do_not_disagree() -> None:
    torch.manual_seed(0)
    config = MLPConfig(input_dim=6, hidden_dims=(8,))
    first = build_mlp(config).eval()
    second = build_mlp(config).eval()
    second.load_state_dict(first.state_dict())

    output = ensemble_output([first, second], make_inputs())

    assert output.extra["mutual_information"] == pytest.approx(0.0, abs=1e-12)
    assert output.extra["disagreement"] == pytest.approx(0.0, abs=1e-12)


def test_the_average_is_computed_over_probabilities() -> None:
    inputs = make_inputs()
    first = make_model(seed=0).eval()
    second = make_model(seed=1).eval()
    with torch.no_grad():
        first_probs = torch.softmax(first(inputs), dim=1).numpy()
        second_probs = torch.softmax(second(inputs), dim=1).numpy()

    output = ensemble_output([first, second], inputs)

    assert output.probs == pytest.approx((first_probs + second_probs) / 2.0)


def test_members_are_left_in_evaluation_mode() -> None:
    first = make_model(seed=0).train()
    second = make_model(seed=1).train()

    ensemble_output([first, second], make_inputs())

    assert all(not model.training for model in (first, second))


def test_an_empty_ensemble_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one member"):
        ensemble_output([], make_inputs())


def test_the_extras_have_the_right_shape() -> None:
    output = ensemble_output([make_model(seed=0), make_model(seed=1)], make_inputs(n_samples=5))

    assert output.probs.shape == (5, 2)
    for name in ("predictive_entropy", "expected_entropy", "mutual_information", "disagreement"):
        assert output.extra[name].shape == (5,)
