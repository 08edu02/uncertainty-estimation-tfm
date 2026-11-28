"""Deep ensembles: average the probabilities of independently trained models.

The members share architecture and training budget and differ only in their
seed, so any disagreement between them comes from the randomness of training,
which is exactly the uncertainty this method is meant to capture.

It is the strongest reference in most comparisons, and the most expensive: five
trainings for five members. If MC Dropout approaches it with one training, that
is a result worth reporting.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from uq.methods._aggregate import predict_probabilities, summarise_passes
from uq.methods.base import PredictiveOutput


def ensemble_output(
    models: Sequence[nn.Module],
    inputs: torch.Tensor,
    *,
    batch_size: int = 256,
) -> PredictiveOutput:
    """Average the members' probabilities and measure their spread.

    Parameters
    ----------
    models:
        Trained members, at least one. They are left in evaluation mode.
    inputs:
        Input tensor of shape ``(n_samples, ...)``, already preprocessed.
    batch_size:
        Samples per forward pass, per member.
    """
    if len(models) < 1:
        raise ValueError("models must contain at least one member")

    passes = []
    for model in models:
        model.eval()
        passes.append(predict_probabilities(model, inputs, batch_size=batch_size))
    return summarise_passes(np.stack(passes))
