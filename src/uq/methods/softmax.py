"""Baseline: the model's own softmax probabilities, with no correction.

This is the method every other one has to beat. Its uncertainty score is
``1 - max(p)``, also called one minus the maximum softmax probability.
"""

from __future__ import annotations

import numpy as np

from uq.methods.base import PredictiveOutput, logits_to_probabilities, uncertainty_from_probs


def softmax_output(logits: np.ndarray) -> PredictiveOutput:
    """Probabilities and uncertainty straight from the logits.

    Parameters
    ----------
    logits:
        Raw model outputs, shape ``(n_samples, n_classes)``.
    """
    probabilities = logits_to_probabilities(logits)
    return PredictiveOutput(
        probs=probabilities,
        uncertainty=uncertainty_from_probs(probabilities),
    )
