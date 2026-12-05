"""Net benefit and decision curves.

A probability is not a decision. To choose a threshold one has to say what a
false positive costs relative to a false negative, and that exchange is what
the *threshold probability* encodes: the action is taken when the score of the
event exceeds ``pt``, which is equivalent to accepting ``pt / (1 - pt)`` false
positives per avoided false negative.

The net benefit turns that trade into one number per threshold:

``NB(pt) = TP / n - (FP / n) * pt / (1 - pt)``

It is measured in units of "true positives per case", so two rules can be
compared on the same axis, and against two references: act on everyone and act
on no one. A rule is useful at a threshold only if it beats both.

In this thesis the event is "the base model errs", the action is "derive the
case" and the score is ``1 - max(p)``, the uncertainty of each method. The same
functions apply to a positive class and a treatment, which is the usual
clinical reading of decision curve analysis; that is why the reference
functions keep the name "treat".

Nothing here is fitted: the scores come from the model under test and the
thresholds are fixed in advance.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

#: Thresholds used in the tables: the range where the two scenarios have
#: something to decide. The risk scores rarely exceed 0.30, so a wider grid
#: would only add empty columns. The curves in the figures use a denser grid.
TABLE_THRESHOLDS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

#: Dense grid for the decision curves.
CURVE_THRESHOLDS: tuple[float, ...] = tuple(
    float(value) for value in np.round(np.arange(0.01, 1.0, 0.01), 2)
)


def net_benefit(
    probabilities: Iterable[float],
    labels: Iterable[int],
    thresholds: Iterable[float] = TABLE_THRESHOLDS,
) -> np.ndarray:
    """Net benefit of acting on every case above each threshold.

    Parameters
    ----------
    probabilities:
        Score of the event, one per case, in ``[0, 1]``. It can be the
        probability of the positive class or the risk of an error.
    labels:
        Binary outcome, 0 or 1, one per case.
    thresholds:
        Threshold scores, strictly between 0 and 1.

    Returns
    -------
    numpy.ndarray
        Net benefit at each threshold, in units of true positives per case.

    Raises
    ------
    ValueError
        If the inputs do not have the same length, the labels are not binary
        or a threshold is outside ``(0, 1)``.
    """
    probs = _as_probabilities(probabilities)
    truth = _as_binary_labels(labels, n_samples=probs.size)
    points = _as_thresholds(thresholds)

    positives = truth.astype(bool)
    n_samples = probs.size
    values = np.empty(points.size, dtype=float)
    for index, threshold in enumerate(points):
        predicted = probs >= threshold
        true_positives = np.count_nonzero(predicted & positives)
        false_positives = np.count_nonzero(predicted & ~positives)
        values[index] = (true_positives - false_positives * _odds(threshold)) / n_samples
    return values


def treat_all_net_benefit(
    labels: Iterable[int],
    thresholds: Iterable[float] = TABLE_THRESHOLDS,
) -> np.ndarray:
    """Net benefit of treating every case, the reference a model has to beat.

    With a prevalence ``p``, treating everyone yields ``p`` true positives per
    case and ``1 - p`` false positives, so its net benefit is
    ``p - (1 - p) * pt / (1 - pt)``.
    """
    truth = _as_binary_labels(labels)
    points = _as_thresholds(thresholds)
    prevalence = float(np.mean(truth))
    return prevalence - (1.0 - prevalence) * _odds(points)


def treat_none_net_benefit(thresholds: Iterable[float] = TABLE_THRESHOLDS) -> np.ndarray:
    """Net benefit of treating nobody: zero at every threshold."""
    return np.zeros(_as_thresholds(thresholds).size, dtype=float)


def _odds(thresholds: np.ndarray) -> np.ndarray:
    """False positives accepted per avoided false negative, at each threshold."""
    return thresholds / (1.0 - thresholds)


def _as_probabilities(values: Iterable[float]) -> np.ndarray:
    probs = np.asarray(values, dtype=float)
    if probs.ndim != 1:
        raise ValueError(f"probabilities must be 1-D, got shape {probs.shape}")
    if probs.size == 0:
        raise ValueError("probabilities must not be empty")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities contain NaN or infinite values")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("probabilities must lie in [0, 1]")
    return probs


def _as_binary_labels(labels: Iterable[int], *, n_samples: int | None = None) -> np.ndarray:
    truth = np.asarray(labels)
    if truth.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {truth.shape}")
    if truth.size == 0:
        raise ValueError("labels must not be empty")
    if n_samples is not None and truth.size != n_samples:
        raise ValueError(f"labels have {truth.size} entries, probabilities have {n_samples}")
    if not np.all(np.isin(truth, (0, 1))):
        raise ValueError("labels must be binary (0 or 1)")
    return truth.astype(np.int64)


def _as_thresholds(thresholds: Iterable[float]) -> np.ndarray:
    points = np.asarray(thresholds, dtype=float)
    if points.ndim != 1:
        raise ValueError(f"thresholds must be 1-D, got shape {points.shape}")
    if points.size == 0:
        raise ValueError("thresholds must not be empty")
    if np.any(points <= 0.0) or np.any(points >= 1.0):
        raise ValueError("thresholds must lie strictly between 0 and 1")
    return points
