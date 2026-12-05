"""Model architectures.

Two scenarios, three models, one contract: a batch of tensors in,
``(batch, n_classes)`` **logits** out. No ``softmax`` here: turning logits into
probabilities is a decision of the uncertainty method, not of the architecture,
and doing it inside the model would make temperature scaling impossible on the
original logits.

The credit scenario uses the MLP as its main model and logistic regression as a
baseline; the image scenario uses the small CNN. There is no dropout in the
logistic regression, so MC Dropout is not applied to it.

The models do not train, do not compute metrics and do not know the dataset.
They receive widths and return an ``nn.Module``.
"""

from __future__ import annotations

import torch
from torch import nn

from uq.models.cnn import CNNConfig, SmallCNN, build_cnn
from uq.models.logistic import LogisticConfig, LogisticRegression, build_logistic
from uq.models.mlp import MLP, MLPConfig, build_mlp

__all__ = [
    "MLP",
    "CNNConfig",
    "LogisticConfig",
    "LogisticRegression",
    "MLPConfig",
    "SmallCNN",
    "build_cnn",
    "build_logistic",
    "build_mlp",
    "build_model",
]


def build_model(
    name: str,
    *,
    input_dim: int | None,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Build one of the three architectures, already on ``device``.

    Parameters
    ----------
    name:
        ``"mlp"``, ``"logistic"`` or ``"cnn"``.
    input_dim:
        Feature width of the tabular models; the CNN ignores it.
    device:
        Device the parameters are moved to.

    Raises
    ------
    ValueError
        If the name is unknown or a tabular model is asked without a width.
    """
    if name == "mlp":
        if input_dim is None:
            raise ValueError("the MLP needs a feature width")
        return build_mlp(MLPConfig(input_dim=input_dim)).to(device)
    if name == "logistic":
        if input_dim is None:
            raise ValueError("the logistic regression needs a feature width")
        return build_logistic(LogisticConfig(input_dim=input_dim)).to(device)
    if name == "cnn":
        return build_cnn(CNNConfig()).to(device)
    raise ValueError(f"unknown model {name!r}")
