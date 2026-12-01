"""Tests for the conformal method: thresholds, coverage and set sizes."""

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
    coverage_by_class,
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


def imbalanced_sample(*, n_majority: int = 950, n_minority: int = 50):
    """A model that is confident on the majority class and unsure on the minority.

    Class 1 is 95 % of the data and gets ``p = 0.97``; class 0 is 5 % and gets
    ``p = 0.55``. That is the shape of the image scenario: a majority that is
    easy and a minority that is not, with a single threshold asked to serve both.
    """
    majority = np.tile([0.03, 0.97], (n_majority, 1))
    minority = np.tile([0.55, 0.45], (n_minority, 1))
    probs = np.vstack([majority, minority])
    labels = np.concatenate([np.ones(n_majority, dtype=int), np.zeros(n_minority, dtype=int)])
    return probs, labels


def test_the_marginal_threshold_matches_the_metric_definition() -> None:
    probs, labels = calibrated_sample(n_samples=500)
    expected = conformal_quantile(nonconformity_scores(probs, labels), alpha=0.1)

    calibration = calibrate_conformal(probs, labels, alpha=0.1)

    assert calibration.quantiles == pytest.approx(np.full(2, expected))
    assert calibration.alpha == 0.1
    assert calibration.n_scores == 500
    assert calibration.class_counts.sum() == 500
    assert calibration.conditional is False


def test_the_coverage_guarantee_holds_on_fresh_data() -> None:
    probs, labels = calibrated_sample()
    calibration = calibrate_conformal(probs[:2000], labels[:2000], alpha=0.1)

    sets = conformal_sets(probs[2000:], calibration)

    assert empirical_coverage(sets, labels[2000:]) == pytest.approx(0.9, abs=0.03)


def test_the_class_conditional_thresholds_are_fitted_one_per_class() -> None:
    probs, labels = imbalanced_sample()

    marginal = calibrate_conformal(probs, labels, alpha=0.1)
    conditional = calibrate_conformal(probs, labels, alpha=0.1, conditional=True)

    assert marginal.quantiles[0] == pytest.approx(marginal.quantiles[1])
    assert conditional.quantiles[0] > conditional.quantiles[1]
    assert conditional.class_counts == pytest.approx([50, 950])
    assert conditional.conditional is True


def test_the_marginal_threshold_hides_a_badly_served_class() -> None:
    # The point of the whole comparison, with a known answer: the average
    # coverage is above 90 % while class 0 is covered zero times.
    probs, labels = imbalanced_sample()
    calibration = calibrate_conformal(probs, labels, alpha=0.1)

    sets = conformal_sets(probs, calibration)

    assert empirical_coverage(sets, labels) >= 0.9
    assert coverage_by_class(sets, labels)[0] == pytest.approx(0.0)


def test_the_class_conditional_threshold_serves_each_class() -> None:
    probs, labels = imbalanced_sample()
    calibration = calibrate_conformal(probs, labels, alpha=0.1, conditional=True)

    sets = conformal_sets(probs, calibration)
    coverage = coverage_by_class(sets, labels)

    assert coverage[0] == pytest.approx(1.0)
    assert coverage[1] == pytest.approx(1.0)


def test_both_classes_get_the_same_threshold_when_their_scores_are_identical() -> None:
    # Both classes have exactly the same nonconformity scores, so there is
    # nothing to condition on and the two per-class thresholds must agree. They
    # are lower than the pooled one only because n is smaller and the
    # finite-sample correction depends on n, which is the honest behaviour.
    rng = np.random.default_rng(3)
    scores = rng.uniform(0.05, 0.6, size=100)
    class_zero = np.column_stack([1.0 - scores, scores])
    class_one = np.column_stack([scores, 1.0 - scores])
    probs = np.vstack([class_zero, class_one])
    labels = np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)])

    marginal = calibrate_conformal(probs, labels, alpha=0.1)
    conditional = calibrate_conformal(probs, labels, alpha=0.1, conditional=True)

    assert conditional.quantiles[0] == pytest.approx(conditional.quantiles[1])
    assert marginal.quantiles[0] <= conditional.quantiles[0]


def test_a_class_with_no_calibration_sample_is_always_included() -> None:
    # Nothing to calibrate on means the conservative choice: include the class
    # rather than silently lose the coverage the method promised.
    probs = np.array([[0.7, 0.3], [0.6, 0.4]])
    labels = np.array([0, 0])

    calibration = calibrate_conformal(probs, labels, alpha=0.1, conditional=True)

    assert calibration.quantiles[1] == pytest.approx(1.0)
    assert np.all(conformal_sets(probs, calibration)[:, 1])


def test_a_thin_class_falls_back_to_the_widest_set_the_data_supports() -> None:
    # Two calibration samples cannot support a 90 % quantile; the largest score
    # is returned and the limitation is documented, not hidden behind an error.
    probs = np.array([[0.7, 0.3], [0.6, 0.4], [0.2, 0.8]])
    labels = np.array([0, 0, 1])

    calibration = calibrate_conformal(probs, labels, alpha=0.1, conditional=True)

    assert calibration.class_counts[0] == 2
    assert calibration.quantiles[0] == pytest.approx(0.4)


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
    calibration = ConformalCalibration(
        quantiles=np.zeros(2),
        class_counts=np.array([50, 50]),
        alpha=0.1,
        conditional=False,
    )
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
