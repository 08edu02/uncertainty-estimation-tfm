"""Logistic regression for the tabular scenario, as a torch module.

It is the simple baseline of the credit scenario: one linear decision boundary,
trained with the same optimiser, the same number of epochs and the same early
stopping as the MLP. That is what makes the comparison useful. If the MLP and
the logistic regression are trained with different budgets, a difference
between them cannot be attributed to the architecture.

The module returns ``n_classes`` logits, exactly like the other models, so
softmax, temperature scaling, the deep ensemble and conformal prediction use
the same code. The multinomial formulation (two logits and cross-entropy) is
the same model as the usual binary logistic regression; it is written this way
only to keep one contract across scenarios.

There is **no dropout**. MC Dropout is therefore not applied to this model, and
the thesis reports it as not applicable instead of adding a mechanism the model
does not have.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LogisticConfig:
    """Shape of the model.

    Attributes
    ----------
    input_dim:
        Number of features the model receives, after encoding.
    n_classes:
        Number of output logits.
    """

    input_dim: int
    n_classes: int = 2


class LogisticRegression(nn.Module):
    """One affine map from features to logits, with a bias term."""

    def __init__(self, config: LogisticConfig) -> None:
        super().__init__()
        _check_config(config)

        self.config = config
        self.linear = nn.Linear(config.input_dim, config.n_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return ``(batch, n_classes)`` logits for ``(batch, input_dim)`` features."""
        return self.linear(features)


def build_logistic(config: LogisticConfig) -> LogisticRegression:
    """Build the model described by ``config``."""
    return LogisticRegression(config)


def _check_config(config: LogisticConfig) -> None:
    """Reject a configuration that would otherwise fail later and obscurely."""
    if config.input_dim < 1:
        raise ValueError(f"input_dim must be positive, got {config.input_dim}")
    if config.n_classes < 2:
        raise ValueError(f"n_classes must be at least 2, got {config.n_classes}")
