"""Tests for the figure helpers, with cases that can be solved on paper."""

from __future__ import annotations

import numpy as np
import pytest

from uq.figures import (
    available_methods,
    conformal_coverages,
    mean_ignoring_empty_bins,
    reliability_curve,
    risk_coverage_curve,
)


def test_an_empty_bin_stays_nan_and_the_rest_is_averaged() -> None:
    matrix = np.array([[1.0, np.nan, 2.0], [3.0, np.nan, 4.0]])

    means = mean_ignoring_empty_bins(matrix)

    assert means[0] == pytest.approx(2.0)
    assert np.isnan(means[1])
    assert means[2] == pytest.approx(3.0)


def test_reliability_curve_averages_confidence_and_accuracy_per_bin() -> None:
    archive = {"labels": np.array([0, 1, 1, 0])}
    probabilities = np.array(
        [
            [0.95, 0.05],  # confidence 0.95, correct
            [0.60, 0.40],  # confidence 0.60, wrong
            [0.40, 0.60],  # confidence 0.60, correct
            [0.15, 0.85],  # confidence 0.85, wrong
        ]
    )

    confidence, accuracy = reliability_curve(archive, probabilities, bins=5)

    # With five bins, 0.95 and 0.85 fall in the last one; 0.60 twice in the third.
    assert np.isnan(confidence[0])
    assert confidence[3] == pytest.approx(0.60)
    assert accuracy[3] == pytest.approx(0.5)
    assert confidence[4] == pytest.approx(0.90)
    assert accuracy[4] == pytest.approx(0.5)


def test_risk_coverage_starts_at_zero_risk_and_ends_at_the_error_rate() -> None:
    archive = {"labels": np.array([1, 1, 0, 0])}
    probabilities = np.array(
        [
            [0.1, 0.9],  # correct, most confident
            [0.4, 0.6],  # correct
            [0.7, 0.3],  # correct
            [0.2, 0.8],  # wrong, least confident of the four
        ]
    )

    coverages, risks = risk_coverage_curve(archive, probabilities)

    assert coverages[0] == pytest.approx(0.01)
    assert coverages[-1] == pytest.approx(1.0)
    assert risks[0] == pytest.approx(0.0)
    assert risks[-1] == pytest.approx(0.25)


def test_a_model_that_is_always_right_has_zero_risk_at_every_coverage() -> None:
    archive = {"labels": np.array([1, 0, 1])}
    probabilities = np.array([[0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])

    _, risks = risk_coverage_curve(archive, probabilities)

    assert np.allclose(risks, 0.0)


def test_conformal_coverage_reports_global_and_per_class() -> None:
    archive = {
        "labels": np.array([0, 1]),
        "sets__marginal": np.array([[1, 0], [1, 0]]),
        "sets__class_conditional": np.array([[1, 0], [0, 1]]),
    }

    coverage = conformal_coverages(archive)

    # The marginal set misses the positive case; Mondrian covers both.
    assert coverage["marginal"]["global"] == pytest.approx(0.5)
    assert coverage["marginal"]["clase_0"] == pytest.approx(1.0)
    assert coverage["marginal"]["clase_1"] == pytest.approx(0.0)
    assert coverage["mondrian"]["global"] == pytest.approx(1.0)
    assert coverage["mondrian"]["clase_1"] == pytest.approx(1.0)


def test_available_methods_follows_the_display_order() -> None:
    archive = {
        "probabilities__ensemble": np.zeros((2, 2)),
        "probabilities__softmax": np.zeros((2, 2)),
        "labels": np.zeros(2),
    }

    assert available_methods(archive) == ["softmax", "ensemble"]
