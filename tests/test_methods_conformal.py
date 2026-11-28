"""Tests for the conformal method: threshold, coverage and set sizes."""

from __future__ import annotations

import numpy as np
import pytest

from uq.methods import (
    ConformalCalibration,
    calibrate_conformal,
    conformal_output,
    conformal_sets,
    logits_to_probabilities,
)
from uq.metrics import (
    average_set_size,
    conformal_quantile,
    empirical_coverage,
    nonconformity_scores,
    share_of_empty_sets,
)


def calibrated_sample(n_samples: int = 4000, seed: int = 0):
    """Probabilities from a model whose labels are drawn from those probabilities."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=1.5, size=(n_samples, 2))
    probs = logits_to_probabilities(logits)
    labels = (rng.random(n_samples) > probs[:, 0]).astype(int)
    return probs, labels


def test_the_threshold_matches_the_metric_definition() -> None:
    probs, labels = calibrated_sample(n_samples=500)
    expected = conformal_quantile(nonconformity_scores(probs, labels), alpha=0.1)

    calibration = calibrate_conformal(probs, labels, alpha=0.1)

    assert calibration.quantile == expected
    assert calibration.alpha == 0.1
    assert calibration.n_scores == 500


def test_the_coverage_guarantee_holds_on_fresh_data() -> None:
    probs, labels = calibrated_sample()
    calibration = calibrate_conformal(probs[:2000], labels[:2000], alpha=0.1)

    sets = conformal_sets(probs[2000:], calibration)

    assert empirical_coverage(sets, labels[2000:]) == pytest.approx(0.9, abs=0.03)


def test_the_output_reports_the_set_size_and_keeps_the_probabilities() -> None:
    probs, labels = calibrated_sample(n_samples=600)
    calibration = calibrate_conformal(probs[:300], labels[:300], alpha=0.1)
    sets = conformal_sets(probs[300:], calibration)

    output = conformal_output(probs[300:], calibration)

    assert output.probs == pytest.approx(probs[300:])
    assert output.uncertainty == pytest.approx(1.0 - probs[300:].max(axis=1))
    assert output.extra["set_size"] == pytest.approx(sets.sum(axis=1).astype(float))
    assert average_set_size(sets) >= 0.0


def test_an_empty_set_is_reported_as_zero() -> None:
    # q = 0 includes only classes with p >= 1, impossible for a two-class row.
    calibration = ConformalCalibration(quantile=0.0, alpha=0.1, n_scores=100)
    probs = np.array([[0.85, 0.15], [0.99, 0.01]])

    output = conformal_output(probs, calibration)

    assert output.extra["set_size"] == pytest.approx([0.0, 0.0])
    assert share_of_empty_sets(conformal_sets(probs, calibration)) == 1.0


def test_an_alpha_outside_the_open_interval_is_rejected() -> None:
    probs, labels = calibrated_sample(n_samples=100)

    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
        calibrate_conformal(probs, labels, alpha=0.0)
    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
        calibrate_conformal(probs, labels, alpha=1.0)
