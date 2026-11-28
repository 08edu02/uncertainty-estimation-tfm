"""Split conformal prediction: prediction sets with a coverage guarantee.

The method does not change the model's probabilities. It reads a calibration
split, takes the finite-sample corrected quantile of the nonconformity scores,
and from then on answers with a **set** of classes instead of a single one.

That is why its output changes shape: the ranking score stays ``1 - max(p)``,
so error detection is identical to the baseline by construction, and what the
thesis compares is the pair (empirical coverage, average set size). A method
that promises 90 % coverage and returns two classes for every sample is worse
than one that promises the same and usually returns one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from uq.methods.base import PredictiveOutput, uncertainty_from_probs
from uq.metrics import conformal as conformal_metrics

DEFAULT_ALPHA = 0.1


@dataclass(frozen=True)
class ConformalCalibration:
    """Threshold learned from the calibration split.

    Attributes
    ----------
    quantile:
        Corrected quantile of the nonconformity scores: include every class with
        ``1 - p`` at or below it.
    alpha:
        Target error rate; the guarantee is coverage of at least ``1 - alpha``,
        marginally.
    n_scores:
        Number of calibration scores the quantile was computed from. It is kept
        because the finite-sample correction depends on it.
    """

    quantile: float
    alpha: float
    n_scores: int


def calibrate_conformal(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> ConformalCalibration:
    """Learn the conformal threshold from calibration probabilities.

    Parameters
    ----------
    probs:
        Calibration probabilities, shape ``(n_samples, n_classes)``, produced by
        the same model that will be used at prediction time.
    labels:
        Calibration integer labels, shape ``(n_samples,)``.
    alpha:
        Target error rate in ``(0, 1)``; ``0.1`` targets 90 % coverage.
    """
    scores = conformal_metrics.nonconformity_scores(probs, labels)
    quantile = conformal_metrics.conformal_quantile(scores, alpha=alpha)
    return ConformalCalibration(quantile=quantile, alpha=alpha, n_scores=int(scores.size))


def conformal_sets(probs: np.ndarray, calibration: ConformalCalibration) -> np.ndarray:
    """Boolean matrix marking the classes inside each prediction set."""
    return conformal_metrics.prediction_sets(probs, calibration.quantile)


def conformal_output(probs: np.ndarray, calibration: ConformalCalibration) -> PredictiveOutput:
    """Probabilities unchanged, plus the size of the set each sample receives.

    A set of size zero means the sample was less confident than the calibrated
    threshold and therefore is not covered; a set of size two means the method
    could not choose.
    """
    sets = conformal_sets(probs, calibration)
    return PredictiveOutput(
        probs=probs,
        uncertainty=uncertainty_from_probs(probs),
        extra={"set_size": sets.sum(axis=1).astype(float)},
    )
