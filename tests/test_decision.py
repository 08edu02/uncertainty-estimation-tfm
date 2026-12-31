"""Tests for the net benefit, with cases that can be solved on paper."""

from __future__ import annotations

import numpy as np
import pytest

from uq.metrics.decision import (
    CURVE_THRESHOLDS,
    TABLE_THRESHOLDS,
    net_benefit,
    treat_all_net_benefit,
    treat_none_net_benefit,
)

LABELS = [1, 1, 0, 0]
PROBABILITIES = [0.9, 0.6, 0.4, 0.1]


def test_net_benefit_of_one_threshold_is_counted_by_hand() -> None:
    value = net_benefit(PROBABILITIES, LABELS, thresholds=[0.5])

    assert value == pytest.approx([0.5])


def test_false_positives_are_penalised_with_the_threshold_odds() -> None:
    value = net_benefit(PROBABILITIES, LABELS, thresholds=[0.3])

    true_positives, false_positives, n_cases = 2.0, 1.0, 4.0
    expected = (true_positives - false_positives * 0.3 / 0.7) / n_cases
    assert value[0] == pytest.approx(expected)


def test_a_threshold_above_every_probability_treats_nobody() -> None:
    value = net_benefit(PROBABILITIES, LABELS, thresholds=[0.95])

    assert value[0] == pytest.approx(0.0)


def test_a_perfect_classifier_earns_the_prevalence_at_every_threshold() -> None:
    value = net_benefit([1.0, 1.0, 0.0, 0.0], LABELS, thresholds=[0.2, 0.5, 0.8])

    assert np.allclose(value, 0.5)


def test_treat_all_matches_the_prevalence_minus_its_false_positives() -> None:
    value = treat_all_net_benefit(LABELS, thresholds=[0.3])

    expected = 0.5 - 0.5 * 0.3 / 0.7
    assert value[0] == pytest.approx(expected)


def test_treat_all_is_zero_at_the_prevalence() -> None:
    value = treat_all_net_benefit(LABELS, thresholds=[0.5])

    assert value[0] == pytest.approx(0.0)


def test_treat_none_is_zero_at_every_threshold() -> None:
    value = treat_none_net_benefit([0.1, 0.5, 0.9])

    assert np.array_equal(value, np.zeros(3))


def test_the_table_and_curve_thresholds_are_usable() -> None:
    assert TABLE_THRESHOLDS == (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    assert all(0.0 < value < 1.0 for value in CURVE_THRESHOLDS)
    assert len(CURVE_THRESHOLDS) == 99


def test_probabilities_and_labels_must_have_the_same_length() -> None:
    with pytest.raises(ValueError, match="probabilities have"):
        net_benefit([0.5, 0.5], [1, 0, 1], thresholds=[0.5])


def test_labels_must_be_binary() -> None:
    with pytest.raises(ValueError, match="binary"):
        net_benefit([0.5, 0.5], [1, 2], thresholds=[0.5])


def test_probabilities_must_lie_between_zero_and_one() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        net_benefit([0.5, 1.2], [1, 0], thresholds=[0.5])
    with pytest.raises(ValueError, match="NaN"):
        net_benefit([0.5, np.nan], [1, 0], thresholds=[0.5])


def test_a_threshold_of_zero_or_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="strictly between"):
        net_benefit(PROBABILITIES, LABELS, thresholds=[0.0])
    with pytest.raises(ValueError, match="strictly between"):
        net_benefit(PROBABILITIES, LABELS, thresholds=[1.0])


def test_empty_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        net_benefit([], [], thresholds=[0.5])
    with pytest.raises(ValueError, match="must not be empty"):
        net_benefit(PROBABILITIES, LABELS, thresholds=[])
