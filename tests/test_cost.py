"""Tests for the cost of each method and for the timing helper."""

from __future__ import annotations

import pytest

from uq.metrics.cost import MethodCost, median_seconds, method_cost, seconds_per_case


def test_each_method_declares_its_trainings_and_passes() -> None:
    assert method_cost("softmax") == MethodCost(trainings=1, forward_passes=1)
    assert method_cost("temperature") == MethodCost(trainings=1, forward_passes=1)
    assert method_cost("conformal") == MethodCost(trainings=1, forward_passes=1)
    assert method_cost("mc_dropout", mc_dropout_passes=50) == MethodCost(
        trainings=1, forward_passes=50
    )
    assert method_cost("ensemble", ensemble_size=5) == MethodCost(trainings=5, forward_passes=5)


def test_an_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        method_cost("magic")


def test_a_cost_needs_at_least_one_training_and_one_pass() -> None:
    with pytest.raises(ValueError, match="trainings"):
        MethodCost(trainings=0, forward_passes=1)
    with pytest.raises(ValueError, match="forward_passes"):
        MethodCost(trainings=1, forward_passes=0)


def test_the_median_discards_the_warmup() -> None:
    calls = []
    ticks = iter([0.0, 1.0, 10.0, 11.0, 20.0, 23.0])

    def run_batch() -> None:
        calls.append(1)

    def timer() -> float:
        return next(ticks)

    result = median_seconds(run_batch, batches=3, warmup=1, timer=timer)

    assert len(calls) == 4
    assert result == pytest.approx(1.0)


def test_the_number_of_batches_and_the_warmup_are_validated() -> None:
    with pytest.raises(ValueError, match="batches"):
        median_seconds(lambda: None, batches=0)
    with pytest.raises(ValueError, match="warmup"):
        median_seconds(lambda: None, batches=1, warmup=-1)


def test_the_time_per_case_divides_the_batch_time() -> None:
    assert seconds_per_case(0.5, batch_size=250) == pytest.approx(0.002)


def test_the_batch_size_and_the_time_are_validated() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        seconds_per_case(0.5, batch_size=0)
    with pytest.raises(ValueError, match="non-negative"):
        seconds_per_case(-0.1, batch_size=10)
