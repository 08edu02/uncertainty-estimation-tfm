"""Tests for the shared output contract and the softmax baseline."""

from __future__ import annotations

import numpy as np
import pytest

from uq.methods.base import PredictiveOutput, logits_to_probabilities, uncertainty_from_probs
from uq.methods.softmax import softmax_output


def test_softmax_matches_a_hand_computed_example() -> None:
    exponential_of_two, exponential_of_one_half = 7.389056, 1.648721
    exponentials = np.array([[exponential_of_two, exponential_of_one_half]])
    expected = exponentials / (exponential_of_two + exponential_of_one_half)

    probabilities = logits_to_probabilities(np.array([[2.0, 0.5]]))

    assert expected == pytest.approx(np.array([[0.817574, 0.182426]]), abs=1e-6)
    assert probabilities == pytest.approx(expected, abs=1e-6)
    assert probabilities.sum() == pytest.approx(1.0)


def test_softmax_stays_finite_for_extreme_logits() -> None:
    probabilities = logits_to_probabilities(np.array([[1000.0, 999.0], [-1000.0, -999.0]]))

    assert np.isfinite(probabilities).all()
    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_softmax_rejects_a_one_dimensional_input() -> None:
    with pytest.raises(ValueError, match="logits must be 2-D"):
        logits_to_probabilities(np.array([1.0, 2.0]))


def test_softmax_rejects_a_single_class() -> None:
    with pytest.raises(ValueError, match="at least two classes"):
        logits_to_probabilities(np.array([[1.0], [2.0]]))


def test_softmax_rejects_non_finite_logits() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        logits_to_probabilities(np.array([[np.inf, 0.0]]))


def test_uncertainty_is_one_minus_the_largest_probability() -> None:
    probs = np.array([[0.8, 0.2], [0.55, 0.45]])

    assert uncertainty_from_probs(probs) == pytest.approx([0.2, 0.45])


def test_the_baseline_returns_probabilities_and_their_uncertainty() -> None:
    output = softmax_output(np.array([[2.0, 0.5], [0.0, 0.0]]))

    assert output.probs.shape == (2, 2)
    assert output.uncertainty == pytest.approx([0.182426, 0.5], abs=1e-6)
    assert output.extra == {}
    assert output.n_samples() == 2


def test_an_output_with_the_wrong_number_of_scores_is_rejected() -> None:
    with pytest.raises(ValueError, match="uncertainty must have shape"):
        PredictiveOutput(probs=np.array([[0.5, 0.5]]), uncertainty=np.array([0.5, 0.5]))


def test_a_negative_uncertainty_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        PredictiveOutput(probs=np.array([[0.5, 0.5]]), uncertainty=np.array([-0.1]))


def test_a_non_finite_uncertainty_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        PredictiveOutput(probs=np.array([[0.5, 0.5]]), uncertainty=np.array([np.nan]))


def test_an_extra_score_of_the_wrong_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="extra"):
        PredictiveOutput(
            probs=np.array([[0.5, 0.5]]),
            uncertainty=np.array([0.5]),
            extra={"mutual_information": np.array([0.1, 0.2])},
        )


def test_probabilities_that_do_not_sum_to_one_are_rejected() -> None:
    with pytest.raises(ValueError, match="must sum to 1"):
        PredictiveOutput(probs=np.array([[0.8, 0.3]]), uncertainty=np.array([0.2]))
