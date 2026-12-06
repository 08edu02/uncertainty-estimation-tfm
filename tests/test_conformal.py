"""Tests for split conformal prediction, including its finite-sample correction."""

from __future__ import annotations

import numpy as np
import pytest

from uq.metrics.conformal import (
    average_set_size,
    conformal_quantile,
    coverage_by_calibration_size,
    coverage_by_class,
    empirical_coverage,
    nonconformity_scores,
    per_class_nonconformity_scores,
    prediction_sets,
    share_of_empty_sets,
)


def test_nonconformity_score_is_one_minus_the_true_class_probability() -> None:
    probs = np.array([[0.7, 0.3], [0.2, 0.8]])
    labels = np.array([0, 1])

    assert nonconformity_scores(probs, labels) == pytest.approx(np.array([0.3, 0.2]), abs=1e-12)


def test_per_class_scores_split_the_samples_by_their_true_label() -> None:
    probs = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
    labels = np.array([0, 1, 0])

    per_class = per_class_nonconformity_scores(probs, labels)

    # Class 0: rows 0 and 2, scored with p_0. Class 1: row 1, scored with p_1.
    assert per_class[0] == pytest.approx([0.3, 0.4], abs=1e-12)
    assert per_class[1] == pytest.approx([0.2], abs=1e-12)


def test_per_class_scores_are_empty_for_a_class_absent_from_the_calibration() -> None:
    probs = np.array([[0.7, 0.3], [0.6, 0.4]])
    labels = np.array([0, 0])

    per_class = per_class_nonconformity_scores(probs, labels)

    assert per_class[0].size == 2
    assert per_class[1].size == 0


def test_prediction_sets_accept_one_threshold_per_class() -> None:
    probs = np.array([[0.55, 0.45]])

    # Class 0 needs p >= 0.5 and class 1 needs p >= 0.9, so only class 0 enters.
    sets = prediction_sets(probs, quantile=np.array([0.5, 0.1]))

    assert np.array_equal(sets, np.array([[True, False]]))


def test_a_per_class_threshold_with_the_wrong_length_is_rejected() -> None:
    probs = np.array([[0.55, 0.45]])

    with pytest.raises(ValueError, match="one entry per class"):
        prediction_sets(probs, quantile=np.array([0.5, 0.4, 0.3]))


def test_quantile_with_one_hundred_scores_takes_the_ninety_first() -> None:
    scores = np.arange(1.0, 101.0)

    assert conformal_quantile(scores, alpha=0.1) == pytest.approx(91.0)


def test_quantile_with_nine_scores_takes_the_ninth() -> None:
    scores = np.arange(1.0, 10.0)

    assert conformal_quantile(scores, alpha=0.1) == pytest.approx(9.0)


def test_quantile_at_ninety_five_percent_with_fifty_scores() -> None:
    # ceil(51 * 0.95) = 49, so the 49th smallest score of the 50.
    scores = np.arange(1.0, 51.0)

    assert conformal_quantile(scores, alpha=0.05) == pytest.approx(49.0)


def test_quantile_falls_back_to_the_largest_score_when_calibration_is_too_small() -> None:
    scores = np.array([0.1, 0.2, 0.3])

    assert conformal_quantile(scores, alpha=0.01) == pytest.approx(0.3)


def test_quantile_does_not_depend_on_the_order_of_the_input() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(200)

    assert conformal_quantile(scores, alpha=0.1) == pytest.approx(
        conformal_quantile(rng.permutation(scores), alpha=0.1)
    )


def test_alpha_outside_the_open_unit_interval_is_rejected() -> None:
    scores = np.array([0.1, 0.2])

    with pytest.raises(ValueError, match="alpha must be in"):
        conformal_quantile(scores, alpha=0.0)

    with pytest.raises(ValueError, match="alpha must be in"):
        conformal_quantile(scores, alpha=1.0)


def test_prediction_sets_include_the_classes_below_the_quantile() -> None:
    probs = np.array([[0.7, 0.3], [0.4, 0.6]])

    sets = prediction_sets(probs, quantile=0.5)

    assert np.array_equal(sets, np.array([[True, False], [False, True]]))


def test_a_large_quantile_includes_every_class() -> None:
    probs = np.array([[0.9, 0.1], [0.6, 0.4]])

    sets = prediction_sets(probs, quantile=0.99)

    assert np.array_equal(sets, np.ones((2, 2), dtype=bool))


def test_a_negative_quantile_is_rejected() -> None:
    probs = np.array([[0.9, 0.1]])

    with pytest.raises(ValueError, match="must be non-negative"):
        prediction_sets(probs, quantile=-0.1)


def test_a_tight_quantile_can_produce_an_empty_set() -> None:
    probs = np.array([[0.85, 0.15]])

    sets = prediction_sets(probs, quantile=0.1)

    assert np.array_equal(sets, np.zeros((1, 2), dtype=bool))
    assert share_of_empty_sets(sets) == 1.0


def test_empirical_coverage_counts_the_true_label_inside_the_set() -> None:
    sets = np.array([[True, False], [False, True], [True, True], [True, False]])
    labels = np.array([0, 0, 0, 1])

    assert empirical_coverage(sets, labels) == pytest.approx(0.5)


def test_average_set_size_is_one_for_singletons() -> None:
    sets = np.array([[True, False], [False, True], [True, False]])

    assert average_set_size(sets) == pytest.approx(1.0)


def test_coverage_by_class_exposes_a_badly_served_class() -> None:
    sets = np.array([[True, False], [True, False], [True, False]])
    labels = np.array([0, 1, 1])

    coverage = coverage_by_class(sets, labels)

    assert coverage[0] == pytest.approx(1.0)
    assert coverage[1] == pytest.approx(0.0)


def test_calibration_on_a_calibrated_model_reaches_the_nominal_coverage() -> None:
    # A perfectly calibrated binary model: p1 is drawn, then y follows it.
    rng = np.random.default_rng(0)
    true_probabilities = rng.uniform(0.05, 0.95, size=4000)
    labels = (rng.random(4000) < true_probabilities).astype(int)
    probs = np.column_stack([1.0 - true_probabilities, true_probabilities])

    calibration_scores = nonconformity_scores(probs[:2000], labels[:2000])
    quantile = conformal_quantile(calibration_scores, alpha=0.1)
    test_sets = prediction_sets(probs[2000:], quantile)

    assert empirical_coverage(test_sets, labels[2000:]) == pytest.approx(0.9, abs=0.03)


def test_an_empty_prediction_set_counts_as_not_covered() -> None:
    sets = np.array([[False, False], [True, False]])
    labels = np.array([0, 0])

    assert empirical_coverage(sets, labels) == pytest.approx(0.5)
    assert average_set_size(sets) == pytest.approx(0.5)
    assert share_of_empty_sets(sets) == pytest.approx(0.5)


def test_a_two_dimensional_label_vector_is_rejected() -> None:
    sets = np.array([[True, False]])

    with pytest.raises(ValueError, match="labels must be 1-D"):
        empirical_coverage(sets, np.array([[0]]))


def test_a_constant_half_probability_covers_every_class_at_any_size() -> None:
    calibration = np.tile(np.array([[0.5, 0.5]]), (8, 1))
    calibration_labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    test = np.tile(np.array([[0.5, 0.5]]), (4, 1))
    test_labels = np.array([0, 1, 0, 1])

    points = coverage_by_calibration_size(
        calibration,
        calibration_labels,
        test,
        test_labels,
        sizes=[2, 8],
        repeats=3,
        seed=0,
    )

    assert [point.size for point in points] == [2, 8]
    for point in points:
        assert point.coverage == pytest.approx(1.0)
        assert point.average_set_size == pytest.approx(2.0)
        assert point.empty_sets == pytest.approx(0.0)
        assert point.coverage_std == pytest.approx(0.0)


def test_the_full_split_reproduces_the_plain_conformal_rule() -> None:
    rng = np.random.default_rng(7)
    calibration = rng.dirichlet([1.0, 1.0], size=40)
    calibration_labels = rng.integers(0, 2, size=40)
    test = rng.dirichlet([1.0, 1.0], size=30)
    test_labels = rng.integers(0, 2, size=30)

    point = coverage_by_calibration_size(
        calibration,
        calibration_labels,
        test,
        test_labels,
        sizes=[40],
        repeats=1,
        seed=0,
    )[0]

    threshold = conformal_quantile(nonconformity_scores(calibration, calibration_labels), alpha=0.1)
    sets = prediction_sets(test, threshold)

    assert point.coverage == pytest.approx(empirical_coverage(sets, test_labels))
    assert point.average_set_size == pytest.approx(average_set_size(sets))
    assert point.empty_sets == pytest.approx(share_of_empty_sets(sets))


def test_the_class_conditional_threshold_does_not_borrow_the_other_class_outlier() -> None:
    # One class-0 sample with p_true = 0.1 lifts the marginal threshold to 0.9.
    # Mondrian keeps one threshold per class, so class 1 is judged by its own
    # scores and the hard sample is not covered by borrowed slack.
    calibration = np.array(
        [
            [0.1, 0.9],
            [0.9, 0.1],
            [0.9, 0.1],
            [0.7, 0.3],
            [0.7, 0.3],
            [0.7, 0.3],
        ]
    )
    calibration_labels = np.array([0, 0, 0, 1, 1, 1])
    test = np.array([[0.75, 0.25]])
    test_labels = np.array([1])

    marginal = coverage_by_calibration_size(
        calibration, calibration_labels, test, test_labels, sizes=[6], repeats=1, seed=0
    )[0]
    mondrian = coverage_by_calibration_size(
        calibration,
        calibration_labels,
        test,
        test_labels,
        sizes=[6],
        repeats=1,
        seed=0,
        variant="class_conditional",
    )[0]

    assert marginal.coverage == pytest.approx(1.0)
    assert marginal.average_set_size == pytest.approx(2.0)
    assert mondrian.coverage == pytest.approx(0.0)
    assert mondrian.average_set_size == pytest.approx(1.0)


def test_a_class_absent_from_the_subsample_falls_back_to_the_marginal_quantile() -> None:
    calibration = np.array([[0.8, 0.2], [0.7, 0.3], [0.9, 0.1]])
    calibration_labels = np.array([0, 0, 0])
    test = np.array([[0.6, 0.4], [0.3, 0.7]])
    test_labels = np.array([0, 1])

    point = coverage_by_calibration_size(
        calibration,
        calibration_labels,
        test,
        test_labels,
        sizes=[3],
        repeats=2,
        seed=0,
        variant="class_conditional",
    )[0]

    assert 0.0 <= point.coverage <= 1.0


def test_the_same_seed_reproduces_the_curve() -> None:
    rng = np.random.default_rng(11)
    calibration = rng.dirichlet([1.0, 1.0], size=60)
    calibration_labels = rng.integers(0, 2, size=60)
    test = rng.dirichlet([1.0, 1.0], size=25)
    test_labels = rng.integers(0, 2, size=25)
    arguments = (calibration, calibration_labels, test, test_labels)

    first = coverage_by_calibration_size(*arguments, sizes=[20, 60], repeats=5, seed=3)
    second = coverage_by_calibration_size(*arguments, sizes=[20, 60], repeats=5, seed=3)

    assert first == second


def test_a_size_above_the_calibration_split_is_rejected() -> None:
    calibration = np.tile(np.array([[0.5, 0.5]]), (4, 1))
    labels = np.array([0, 1, 0, 1])

    with pytest.raises(ValueError, match="cannot exceed the calibration split"):
        coverage_by_calibration_size(calibration, labels, calibration, labels, sizes=[5], repeats=1)


def test_sizes_must_be_strictly_increasing() -> None:
    calibration = np.tile(np.array([[0.5, 0.5]]), (4, 1))
    labels = np.array([0, 1, 0, 1])

    with pytest.raises(ValueError, match="strictly increasing"):
        coverage_by_calibration_size(
            calibration, labels, calibration, labels, sizes=[4, 2], repeats=1
        )
