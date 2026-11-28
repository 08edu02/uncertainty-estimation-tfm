"""Common contract of the five uncertainty methods.

A method is a way of turning a model's output into the same object: a matrix of
probabilities, one uncertainty score per sample, and whatever extra scores only
that method can offer. Having a single object is what makes the comparison
possible: the evaluation code never has to ask which method produced a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from uq.metrics._checks import check_probabilities


@dataclass(frozen=True, eq=False)
class PredictiveOutput:
    """What every method returns.

    Attributes
    ----------
    probs:
        Probabilities after the method's own correction, shape
        ``(n_samples, n_classes)``. Rows sum to one. For conformal prediction
        they are the model's probabilities unchanged: that method acts on the
        sets, not on the scores.
    uncertainty:
        One score per sample, shape ``(n_samples,)``, where a larger value means
        less certainty. It is ``1 - max(probs)`` for the four score-based
        methods, so the same score is compared across them.
    extra:
        Additional scores, each of shape ``(n_samples,)``. MC Dropout and the
        ensemble add ``predictive_entropy``, ``expected_entropy``,
        ``mutual_information`` and ``disagreement``; conformal adds
        ``set_size``.
    """

    probs: np.ndarray
    uncertainty: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        probs = check_probabilities(self.probs)
        n_samples = probs.shape[0]

        uncertainty = np.asarray(self.uncertainty, dtype=float)
        if uncertainty.shape != (n_samples,):
            raise ValueError(f"uncertainty must have shape ({n_samples},), got {uncertainty.shape}")
        if not np.isfinite(uncertainty).all():
            raise ValueError("uncertainty contains non-finite values")
        if np.any(uncertainty < 0.0):
            raise ValueError("uncertainty must be non-negative")

        for name, values in self.extra.items():
            array = np.asarray(values)
            if array.shape != (n_samples,):
                raise ValueError(
                    f"extra[{name!r}] must have shape ({n_samples},), got {array.shape}"
                )

    def n_samples(self) -> int:
        """Number of samples the output describes."""
        return int(np.asarray(self.probs).shape[0])


def logits_to_probabilities(logits: np.ndarray) -> np.ndarray:
    """Turn ``(n_samples, n_classes)`` logits into probabilities.

    The maximum is subtracted before exponentiating, so logits around 1 000 do
    not overflow and logits around -1 000 do not underflow to a zero row.
    """
    values = np.asarray(logits, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"logits must be 2-D (n_samples, n_classes), got shape {values.shape}")
    if values.shape[1] < 2:
        raise ValueError(f"logits must have at least two classes, got {values.shape[1]}")
    if not np.isfinite(values).all():
        raise ValueError("logits contains non-finite values")

    shifted = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def uncertainty_from_probs(probs: np.ndarray) -> np.ndarray:
    """``1 - max(p)`` per sample: the score used to compare the four score methods."""
    checked = check_probabilities(probs)
    return 1.0 - checked.max(axis=1)
