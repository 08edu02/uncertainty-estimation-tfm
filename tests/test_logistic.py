"""Tests for the logistic regression baseline."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from uq.models.logistic import LogisticConfig, build_logistic


def test_the_model_returns_one_logit_per_class() -> None:
    model = build_logistic(LogisticConfig(input_dim=5))

    logits = model(torch.zeros(3, 5))

    assert logits.shape == (3, 2)
    assert torch.isfinite(logits).all()


def test_the_decision_boundary_is_linear() -> None:
    model = build_logistic(LogisticConfig(input_dim=2))
    with torch.no_grad():
        model.linear.weight.copy_(torch.tensor([[1.0, -2.0], [-1.0, 2.0]]))
        model.linear.bias.copy_(torch.tensor([0.5, -0.5]))

    first = model(torch.tensor([[1.0, 3.0]])).detach().numpy()[0]
    second = model(torch.tensor([[2.0, 6.0]])).detach().numpy()[0]
    output_at_the_midpoint = model(torch.tensor([[1.5, 4.5]])).detach().numpy()[0]
    midpoint_of_the_outputs = (first + second) / 2.0

    assert np.allclose(output_at_the_midpoint, midpoint_of_the_outputs)


def test_there_is_no_dropout_so_mc_dropout_does_not_apply() -> None:
    model = build_logistic(LogisticConfig(input_dim=4))

    assert not any(isinstance(module, nn.Dropout) for module in model.modules())


def test_the_parameter_count_is_the_affine_one() -> None:
    model = build_logistic(LogisticConfig(input_dim=7))

    n_features, n_classes = 7, 2
    n_weights = n_features * n_classes
    n_biases = n_classes
    assert sum(parameter.numel() for parameter in model.parameters()) == n_weights + n_biases


def test_the_output_changes_if_the_features_change() -> None:
    model = build_logistic(LogisticConfig(input_dim=3))

    first = model(torch.zeros(1, 3))
    second = model(torch.ones(1, 3))

    assert not torch.allclose(first, second)


def test_an_input_dimension_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="input_dim must be positive"):
        build_logistic(LogisticConfig(input_dim=0))


def test_fewer_than_two_classes_is_rejected() -> None:
    with pytest.raises(ValueError, match="n_classes must be at least 2"):
        build_logistic(LogisticConfig(input_dim=3, n_classes=1))
