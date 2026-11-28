"""Temperature scaling: one parameter that fixes most of the overconfidence.

The logits are divided by a positive number ``T`` before the softmax. Dividing
by the same positive number cannot change which logit is largest, so the
predicted class and the accuracy stay exactly the same: only the confidence
changes. ``T`` is fitted on the validation split by minimising the negative log
likelihood, never on the test split.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from uq.methods.base import PredictiveOutput, logits_to_probabilities, uncertainty_from_probs
from uq.metrics import nll
from uq.metrics._checks import check_labels

DEFAULT_TEMPERATURE_BOUNDS = (0.05, 20.0)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    bounds: tuple[float, float] = DEFAULT_TEMPERATURE_BOUNDS,
) -> float:
    """Temperature that minimises the NLL of ``logits / T`` on the given data.

    The search runs over ``log T`` so that ``T`` stays positive without a
    constrained solver, and it is bounded: a temperature at either bound means
    the validation data wanted a sharper or flatter model than the box allows,
    which is worth noticing.

    Parameters
    ----------
    logits:
        Validation logits, shape ``(n_samples, n_classes)``.
    labels:
        Validation integer labels, shape ``(n_samples,)``.
    bounds:
        Positive lower and upper limits for ``T``.
    """
    checked_logits = _check_logits(logits)
    checked_labels = check_labels(
        labels, n_samples=checked_logits.shape[0], n_classes=checked_logits.shape[1]
    )
    low, high = _check_bounds(bounds)

    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        return nll(logits_to_probabilities(checked_logits / temperature), checked_labels)

    result = minimize_scalar(
        objective,
        bounds=(float(np.log(low)), float(np.log(high))),
        method="bounded",
        options={"xatol": 1e-8},
    )
    return float(np.exp(result.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> PredictiveOutput:
    """Probabilities after dividing the logits by ``temperature``.

    Parameters
    ----------
    logits:
        Raw model outputs, shape ``(n_samples, n_classes)``.
    temperature:
        Positive scale fitted on validation data.
    """
    checked_logits = _check_logits(logits)
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and positive, got {temperature}")

    probabilities = logits_to_probabilities(checked_logits / temperature)
    return PredictiveOutput(
        probs=probabilities,
        uncertainty=uncertainty_from_probs(probabilities),
    )


def _check_logits(logits: np.ndarray) -> np.ndarray:
    """Validate a logit matrix and return it as ``float``."""
    values = np.asarray(logits, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"logits must be 2-D (n_samples, n_classes), got shape {values.shape}")
    if values.shape[1] < 2:
        raise ValueError(f"logits must have at least two classes, got {values.shape[1]}")
    if not np.isfinite(values).all():
        raise ValueError("logits contains non-finite values")
    return values


def _check_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    """Validate the temperature search interval."""
    low, high = bounds
    if not (0.0 < low < high):
        raise ValueError(f"bounds must satisfy 0 < low < high, got {bounds}")
    return float(low), float(high)
