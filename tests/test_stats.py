"""Tests for the bootstrap and the paired Wilcoxon test."""

from __future__ import annotations

import numpy as np
import pytest

from uq.metrics.stats import bootstrap_values, percentile_interval, wilcoxon_paired


def test_the_point_estimate_and_one_row_per_resample_are_returned() -> None:
    values = np.arange(100, dtype=float)

    estimate, resamples = bootstrap_values(
        lambda index: np.array([values[index].mean(), values[index].std()]),
        values.size,
        n_resamples=50,
        seed=0,
    )

    assert estimate.shape == (2,)
    assert resamples.shape == (50, 2)
    assert estimate[0] == pytest.approx(values.mean())


def test_the_same_seed_returns_the_same_resamples() -> None:
    def size_and_first_index(index: np.ndarray) -> np.ndarray:
        return np.array([float(index.size), float(index[0])])

    first = bootstrap_values(size_and_first_index, n_samples=30, n_resamples=20, seed=7)
    second = bootstrap_values(size_and_first_index, n_samples=30, n_resamples=20, seed=7)

    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_a_statistic_that_changes_shape_is_rejected() -> None:
    def statistic(index: np.ndarray) -> np.ndarray:
        return np.zeros(2) if index[0] == 0 else np.zeros(3)

    with pytest.raises(ValueError, match="changed shape"):
        bootstrap_values(statistic, n_samples=10, n_resamples=5)


def test_a_statistic_that_is_not_one_dimensional_is_rejected() -> None:
    with pytest.raises(ValueError, match="1-D array"):
        bootstrap_values(lambda index: np.zeros((2, 2)), n_samples=10, n_resamples=5)


def test_the_interval_ignores_undefined_resamples() -> None:
    column = np.array([1.0, 2.0, np.nan, 3.0, 4.0])

    low, high = percentile_interval(column, confidence=0.5)

    assert np.isfinite(low) and np.isfinite(high)
    assert low <= high


def test_the_interval_fails_if_every_resample_is_undefined() -> None:
    with pytest.raises(ValueError, match="no defined value"):
        percentile_interval(np.array([np.nan, np.nan]))


def test_a_constant_has_a_degenerate_interval() -> None:
    low, high = percentile_interval(np.full(100, 3.0))

    assert low == pytest.approx(3.0)
    assert high == pytest.approx(3.0)


def test_the_confidence_level_changes_the_width() -> None:
    values = np.random.default_rng(0).normal(size=500)

    narrow = percentile_interval(values, confidence=0.80)
    wide = percentile_interval(values, confidence=0.99)

    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_five_pairs_all_in_the_same_direction_cannot_reach_five_percent() -> None:
    result = wilcoxon_paired([0.9, 0.91, 0.92, 0.93, 0.94], [0.8, 0.81, 0.82, 0.83, 0.84])

    assert result.n_pairs == 5
    assert result.p_value == pytest.approx(0.0625)
    assert result.effect_size == pytest.approx(1.0)


def test_a_symmetric_set_of_differences_has_no_effect() -> None:
    result = wilcoxon_paired([1, 2, 3, -1, -2, -3], [0, 0, 0, 0, 0, 0])

    assert result.effect_size == pytest.approx(0.0)


def test_identical_values_have_no_evidence_of_a_difference() -> None:
    result = wilcoxon_paired([0.5, 0.6, 0.7], [0.5, 0.6, 0.7])

    assert result.p_value == pytest.approx(1.0)
    assert result.effect_size == pytest.approx(0.0)
    assert "zero" in result.note


def test_undefined_pairs_are_dropped_together() -> None:
    result = wilcoxon_paired([0.9, None, 0.8, 0.7], [0.7, 0.6, np.nan, 0.6])

    assert result.n_pairs == 2


def test_the_two_sequences_must_have_the_same_length() -> None:
    with pytest.raises(ValueError, match="same length"):
        wilcoxon_paired([0.9, 0.8], [0.7])


def test_fewer_than_two_pairs_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least two complete pairs"):
        wilcoxon_paired([0.9], [0.7])
