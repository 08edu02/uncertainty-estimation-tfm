"""MC Dropout: keep dropout on at prediction time and average many passes.

Each pass uses a different random subset of the representation the classifier
reads, so the passes behave like a small ensemble obtained for the price of one
training run. Two details make it work:

* only the ``dropout`` modules are switched to training mode; everything else
  stays in evaluation mode, so no other layer changes behaviour;
* probabilities are averaged, not logits, because the mean of logits is not the
  logit of the mean probability.

The price is paid at prediction time: ``n_passes`` forward passes instead of one.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from uq.methods._aggregate import predict_probabilities, summarise_passes
from uq.methods.base import PredictiveOutput

DROPOUT_MODULES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)
DEFAULT_PASSES = 50


def mc_dropout_output(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    n_passes: int = DEFAULT_PASSES,
    batch_size: int = 256,
    seed: int = 0,
) -> PredictiveOutput:
    """Average ``n_passes`` stochastic predictions and measure their spread.

    Parameters
    ----------
    model:
        Trained model with at least one dropout module.
    inputs:
        Input tensor of shape ``(n_samples, ...)``, already preprocessed.
    n_passes:
        Number of stochastic forward passes.
    batch_size:
        Samples per forward pass.
    seed:
        Seed of the dropout masks. The global generator is restored afterwards,
        so calling this function does not disturb the caller's randomness.
    """
    if n_passes < 1:
        raise ValueError(f"n_passes must be at least 1, got {n_passes}")
    if not any(isinstance(module, DROPOUT_MODULES) for module in model.modules()):
        raise ValueError("model has no dropout module; MC Dropout would be deterministic")

    rng_state = torch.random.get_rng_state()
    cuda_states = None
    try:
        torch.manual_seed(seed)
        device = next(model.parameters()).device
        if device.type == "cuda":
            cuda_states = torch.cuda.get_rng_state_all()
            torch.cuda.manual_seed_all(seed)

        with dropout_enabled(model):
            passes = [
                predict_probabilities(model, inputs, batch_size=batch_size) for _ in range(n_passes)
            ]
    finally:
        torch.random.set_rng_state(rng_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    return summarise_passes(np.stack(passes))


@contextmanager
def dropout_enabled(model: nn.Module) -> Iterator[None]:
    """Run the block with dropout active and every other module in eval mode.

    The previous training flag is restored on exit, including when an exception
    is raised inside the block.
    """
    was_training = model.training
    model.eval()
    for module in model.modules():
        if isinstance(module, DROPOUT_MODULES):
            module.train()
    try:
        yield
    finally:
        model.train(was_training)
