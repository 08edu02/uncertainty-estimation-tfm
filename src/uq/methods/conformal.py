"""Split conformal prediction: prediction sets with a coverage guarantee.

The method does not change the model's probabilities. It reads a calibration
split, takes the finite-sample corrected quantile of the nonconformity scores,
and from then on answers with a **set** of classes instead of a single one.

That is why its output changes shape: the ranking score stays ``1 - max(p)``,
so error detection is identical to the baseline by construction, and what the
thesis compares is the pair (empirical coverage, average set size). A method
that promises 90 % coverage and returns two classes for every sample is worse
than one that promises the same and usually returns one.

Two variants are implemented, and the experiment reports both:

``marginal``
    One quantile for every class. The guarantee is an average over the whole
    population, so a class can be badly served while the average still looks
    right.
``class_conditional``
    One quantile per class, computed from that class's calibration samples
    (Mondrian conformal prediction). The guarantee becomes conditional on the
    true class; the sets get wider, because each class must clear its own bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from uq.methods.base import PredictiveOutput, uncertainty_from_probs
from uq.metrics import conformal as conformal_metrics

DEFAULT_ALPHA = 0.1

# Threshold used when a class has no calibration sample at all. A score of
# ``1 - p`` never exceeds 1, so the class always enters the set: with nothing to
# calibrate on, the conservative choice is to include rather than to lose the
# coverage the method promised.
UNCALIBRATED_CLASS_QUANTILE = 1.0


@dataclass(frozen=True, eq=False)
class ConformalCalibration:
    """Thresholds learned from the calibration split.

    Attributes
    ----------
    quantiles:
        One nonconformity threshold per class, shape ``(n_classes,)``. A class
        enters the prediction set when ``1 - p`` is at or below its own
        threshold. The marginal variant fills every entry with the same number;
        the class-conditional variant gives each class its own.
    class_counts:
        Calibration samples available per class, shape ``(n_classes,)``. The
        finite-sample correction depends on these, and a class with few samples
        gets a threshold that cannot honour the nominal level.
    alpha:
        Target error rate; the guarantee is coverage of at least ``1 - alpha``.
    conditional:
        ``True`` when the thresholds were fitted per class.
    """

    quantiles: np.ndarray
    class_counts: np.ndarray
    alpha: float
    conditional: bool

    @property
    def n_scores(self) -> int:
        """Total calibration samples behind the thresholds."""
        return int(self.class_counts.sum())


def calibrate_conformal(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    alpha: float = DEFAULT_ALPHA,
    conditional: bool = False,
) -> ConformalCalibration:
    """Learn the conformal thresholds from calibration probabilities.

    Parameters
    ----------
    probs:
        Calibration probabilities, shape ``(n_samples, n_classes)``, produced by
        the same model that will be used at prediction time.
    labels:
        Calibration integer labels, shape ``(n_samples,)``.
    alpha:
        Target error rate in ``(0, 1)``; ``0.1`` targets 90 % coverage.
    conditional:
        ``False`` for one threshold shared by every class (marginal coverage),
        ``True`` for one threshold per class (coverage conditional on the class).
    """
    per_class = conformal_metrics.per_class_nonconformity_scores(probs, labels)
    class_counts = np.array([scores.size for scores in per_class])

    if conditional:
        quantiles = np.array([_class_quantile(scores, alpha) for scores in per_class])
    else:
        pooled = np.concatenate(per_class)
        quantiles = np.full(
            class_counts.size, conformal_metrics.conformal_quantile(pooled, alpha=alpha)
        )

    return ConformalCalibration(
        quantiles=quantiles,
        class_counts=class_counts,
        alpha=alpha,
        conditional=conditional,
    )


def _class_quantile(scores: np.ndarray, alpha: float) -> float:
    """Quantile for one class, with the empty-class case made explicit."""
    if scores.size == 0:
        return UNCALIBRATED_CLASS_QUANTILE
    return conformal_metrics.conformal_quantile(scores, alpha=alpha)


def conformal_sets(probs: np.ndarray, calibration: ConformalCalibration) -> np.ndarray:
    """Boolean matrix marking the classes inside each prediction set."""
    return conformal_metrics.prediction_sets(probs, calibration.quantiles)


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
