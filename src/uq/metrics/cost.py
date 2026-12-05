"""Price of each uncertainty method: trainings, forward passes and seconds.

The experiment gives every method the same training budget per model, but the
methods do not cost the same to run: an ensemble trains one model per member and
MC Dropout evaluates the model once per pass. Those are structural facts and are
counted here.

The latency of a pass is measured apart, because it depends on the machine and
on the batch size. It is always reported next to both and is never compared
across machines.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

DEFAULT_BATCHES = 100
DEFAULT_WARMUP_BATCHES = 5


@dataclass(frozen=True)
class MethodCost:
    """How many models and passes a method needs to answer one case.

    Attributes
    ----------
    trainings:
        Models trained per run. ``1`` for every method except the ensemble,
        which trains one per member.
    forward_passes:
        Evaluations of the model per prediction. ``1`` for the methods that read
        a single output, ``n_passes`` for MC Dropout and one per member for the
        ensemble.
    """

    trainings: int
    forward_passes: int

    def __post_init__(self) -> None:
        if self.trainings < 1:
            raise ValueError(f"trainings must be at least 1, got {self.trainings}")
        if self.forward_passes < 1:
            raise ValueError(f"forward_passes must be at least 1, got {self.forward_passes}")


def method_cost(
    method: str,
    *,
    ensemble_size: int = 5,
    mc_dropout_passes: int = 50,
) -> MethodCost:
    """Trainings and passes of ``method``, relative to a single model.

    Parameters
    ----------
    method:
        ``"softmax"``, ``"temperature"``, ``"mc_dropout"``, ``"ensemble"`` or
        ``"conformal"``.
    ensemble_size:
        Members of the deep ensemble; one training and one pass each.
    mc_dropout_passes:
        Stochastic passes of MC Dropout.

    Raises
    ------
    ValueError
        If the method is unknown or a count is not positive.
    """
    if method in ("softmax", "temperature", "conformal"):
        return MethodCost(trainings=1, forward_passes=1)
    if method == "mc_dropout":
        return MethodCost(trainings=1, forward_passes=mc_dropout_passes)
    if method == "ensemble":
        return MethodCost(trainings=ensemble_size, forward_passes=ensemble_size)
    raise ValueError(f"unknown method {method!r}")


def median_seconds(
    run_batch: Callable[[], None],
    *,
    batches: int = DEFAULT_BATCHES,
    warmup: int = DEFAULT_WARMUP_BATCHES,
    timer: Callable[[], float] = time.perf_counter,
) -> float:
    """Median seconds of ``batches`` calls to ``run_batch``.

    The first ``warmup`` calls are discarded: the first pass pays for lazy
    initialisation and for the caches of the library, and including it would
    report the cost of the first pass instead of the cost of a pass.

    Parameters
    ----------
    run_batch:
        Callable that performs one batch of work and returns nothing.
    batches:
        Measured calls, at least one.
    warmup:
        Discarded calls before the measurement.
    timer:
        Monotonic clock, ``time.perf_counter`` by default. It is a parameter so
        that a test can supply a known sequence.

    Raises
    ------
    ValueError
        If ``batches`` is not positive or ``warmup`` is negative.
    """
    if batches < 1:
        raise ValueError(f"batches must be at least 1, got {batches}")
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")

    for _ in range(warmup):
        run_batch()

    durations = []
    for _ in range(batches):
        start = timer()
        run_batch()
        durations.append(timer() - start)
    return float(np.median(durations))


def seconds_per_case(seconds_per_batch: float, *, batch_size: int) -> float:
    """Seconds per sample, from the time of a batch of ``batch_size`` samples.

    Parameters
    ----------
    seconds_per_batch:
        Time of one batch, in seconds.
    batch_size:
        Samples in that batch, at least one.

    Raises
    ------
    ValueError
        If the batch size is not positive or the time is negative.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if seconds_per_batch < 0.0:
        raise ValueError(f"seconds_per_batch must be non-negative, got {seconds_per_batch}")
    return float(seconds_per_batch) / batch_size
