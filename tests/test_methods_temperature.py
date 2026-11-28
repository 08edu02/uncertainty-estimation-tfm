"""Tests for temperature scaling: invariance, recovery and reference cases."""

from __future__ import annotations

import numpy as np
import pytest

from uq.methods import apply_temperature, fit_temperature, logits_to_probabilities, softmax_output
from uq.metrics import nll


def overconfident_sample(n_samples: int = 20_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Logits whose true temperature is 2: labels drawn from logits_to_probabilities(logits / 2)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=2.0, size=(n_samples, 2))
    true_probs = logits_to_probabilities(logits / 2.0)
    labels = (rng.random(n_samples) > true_probs[:, 0]).astype(int)
    return logits, labels


def test_temperature_one_reproduces_the_baseline() -> None:
    logits = np.array([[2.0, 0.5], [-1.0, 3.0]])

    assert apply_temperature(logits, 1.0).probs == pytest.approx(softmax_output(logits).probs)


def test_temperature_never_changes_the_predicted_class() -> None:
    logits = np.array([[2.0, 0.5], [-1.0, 3.0], [0.2, 0.1]])
    baseline = softmax_output(logits).probs.argmax(axis=1)

    for temperature in (0.2, 0.5, 1.0, 3.0, 10.0):
        scaled = apply_temperature(logits, temperature).probs.argmax(axis=1)
        assert np.array_equal(scaled, baseline)


def test_fitting_recovers_the_temperature_used_to_generate_the_labels() -> None:
    logits, labels = overconfident_sample()

    temperature = fit_temperature(logits, labels)

    assert temperature == pytest.approx(2.0, abs=0.15)


def test_fitting_reduces_the_nll_of_an_overconfident_model() -> None:
    logits, labels = overconfident_sample()

    before = nll(apply_temperature(logits, 1.0).probs, labels)
    after = nll(apply_temperature(logits, fit_temperature(logits, labels)).probs, labels)

    assert after < before


def test_a_non_positive_temperature_is_rejected() -> None:
    logits = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError, match="finite and positive"):
        apply_temperature(logits, 0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        apply_temperature(logits, -1.0)


def test_invalid_bounds_are_rejected() -> None:
    logits, labels = overconfident_sample(n_samples=10)

    with pytest.raises(ValueError, match="0 < low < high"):
        fit_temperature(logits, labels, bounds=(0.0, 5.0))
    with pytest.raises(ValueError, match="0 < low < high"):
        fit_temperature(logits, labels, bounds=(5.0, 1.0))


def test_labels_of_the_wrong_length_are_rejected() -> None:
    logits, labels = overconfident_sample(n_samples=10)

    with pytest.raises(ValueError, match="labels must have 10 elements"):
        fit_temperature(logits, labels[:-1])


def test_the_fitted_temperature_is_inside_the_search_box() -> None:
    logits, labels = overconfident_sample()

    temperature = fit_temperature(logits, labels, bounds=(0.5, 1.5))

    assert 0.5 <= temperature <= 1.5
