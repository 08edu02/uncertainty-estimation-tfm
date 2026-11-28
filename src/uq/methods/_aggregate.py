"""Shared machinery for the two methods that average several predictions.

MC Dropout and deep ensembles both produce a stack of probability matrices,
one per pass or per member, and then summarise it. Keeping the summary in one
place guarantees that both methods compute the disagreement the same way; if
they did not, a difference between them could come from the arithmetic instead
of from the method.

The decomposition follows the usual total/aleatoric/epistemic split:

* ``predictive_entropy`` is the entropy of the averaged probabilities (total
  uncertainty);
* ``expected_entropy`` is the average of the per-pass entropies (the part that
  more data would not remove);
* ``mutual_information`` is the difference, clipped at zero (the part that more
  data could remove);
* ``disagreement`` is the variation ratio: the share of passes whose predicted
  class differs from the majority.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from uq.methods.base import PredictiveOutput, uncertainty_from_probs
from uq.metrics import predictive_entropy
from uq.metrics._checks import check_probabilities


def predict_probabilities(model: nn.Module, inputs: torch.Tensor, *, batch_size: int) -> np.ndarray:
    """Softmax probabilities of ``model`` on ``inputs``, computed in batches.

    The model's current train/eval mode is left untouched, so the caller decides
    whether dropout is active. Gradients are not recorded.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    device = next(model.parameters()).device
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, inputs.shape[0], batch_size):
            batch = inputs[start : start + batch_size].to(device)
            logits = model(batch)
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def summarise_passes(pass_probs: np.ndarray) -> PredictiveOutput:
    """Average a stack of probability matrices and describe their spread.

    Parameters
    ----------
    pass_probs:
        Probabilities of shape ``(n_passes, n_samples, n_classes)``.
    """
    values = np.asarray(pass_probs, dtype=float)
    if values.ndim != 3:
        raise ValueError(
            f"pass_probs must be 3-D (n_passes, n_samples, n_classes), got shape {values.shape}"
        )
    if values.shape[0] < 1:
        raise ValueError("pass_probs must contain at least one pass")

    mean_probs = check_probabilities(values.mean(axis=0))
    per_pass_entropy = predictive_entropy(values.reshape(-1, values.shape[2])).reshape(
        values.shape[:2]
    )
    total_entropy = predictive_entropy(mean_probs)
    mutual_information = np.clip(total_entropy - per_pass_entropy.mean(axis=0), 0.0, None)

    return PredictiveOutput(
        probs=mean_probs,
        uncertainty=uncertainty_from_probs(mean_probs),
        extra={
            "predictive_entropy": total_entropy,
            "expected_entropy": per_pass_entropy.mean(axis=0),
            "mutual_information": mutual_information,
            "disagreement": _variation_ratio(values.argmax(axis=2), values.shape[2]),
        },
    )


def _variation_ratio(predictions: np.ndarray, n_classes: int) -> np.ndarray:
    """One minus the relative frequency of the majority predicted class."""
    n_passes = predictions.shape[0]
    counts = np.stack(
        [(predictions == class_index).sum(axis=0) for class_index in range(n_classes)], axis=1
    )
    return 1.0 - counts.max(axis=1) / n_passes
