"""Training loop shared by both scenarios and both architectures.

The loop is deliberately plain: cross-entropy, Adam, one pass over the training
split per epoch, early stopping on the validation loss, and the best validation
state kept in memory and restored at the end. Every method is then evaluated
with the same recipe, so a difference in the results is a difference between
uncertainty methods and not between training budgets.

Class weights are not used. The credit dataset is imbalanced (22 % default), but
this work compares calibration, not accuracy; reweighting would change the
probabilities and make the scenarios less comparable for no gain in what is
being measured.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from uq.utils import seed_everything

EVALUATION_BATCH_SIZE = 512


@dataclass(frozen=True)
class TrainingConfig:
    """How long and how fast to train.

    Attributes
    ----------
    epochs:
        Maximum number of passes over the training split.
    batch_size:
        Samples per gradient step.
    learning_rate:
        Step size of Adam.
    weight_decay:
        L2 penalty of Adam; zero by default, because regularisation here would
        need its own validation and the comparison is about uncertainty.
    patience:
        Consecutive epochs without a better validation loss that end training.
    seed:
        Seed of every random source, recorded with the result.
    """

    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}")
        if self.patience < 1:
            raise ValueError(f"patience must be at least 1, got {self.patience}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")


@dataclass(frozen=True)
class TrainingResult:
    """Trained model plus the evidence of how it was trained.

    Attributes
    ----------
    model:
        The model restored to its best validation state, in evaluation mode.
    history:
        One entry per epoch that ran, with ``epoch``, ``train_loss``,
        ``val_loss`` and ``val_accuracy``.
    best_epoch:
        Epoch (1-based) whose validation loss was the lowest.
    best_val_loss:
        That lowest validation loss.
    stopped_early:
        Whether training ended because of patience instead of the epoch limit.
    """

    model: nn.Module
    history: list[dict[str, float]]
    best_epoch: int
    best_val_loss: float
    stopped_early: bool


def train_model(
    model_factory: Callable[[], nn.Module],
    train_inputs: torch.Tensor,
    train_labels: torch.Tensor,
    val_inputs: torch.Tensor,
    val_labels: torch.Tensor,
    config: TrainingConfig,
) -> TrainingResult:
    """Train a freshly built model and return it at its best validation state.

    The model is received as a factory, not as an instance, on purpose: the
    initial weights are random, so building the model *before* seeding would
    make two runs with the same seed start from different points and look
    irreproducible for a reason that is invisible in the training loop.

    Parameters
    ----------
    model_factory:
        Callable that returns a new, untrained model. It is invoked after the
        seed is fixed.
    train_inputs:
        Training features, shape ``(n_train, ...)``.
    train_labels:
        Training integer labels, shape ``(n_train,)``.
    val_inputs:
        Validation features used only to choose when to stop.
    val_labels:
        Validation integer labels.
    config:
        Epochs, batch size, learning rate, patience and seed.
    """
    _check_tensors(train_inputs, train_labels, name="train")
    _check_tensors(val_inputs, val_labels, name="val")

    seed_everything(config.seed)
    model = model_factory()
    if not isinstance(model, nn.Module):
        raise TypeError(f"model_factory must return an nn.Module, got {type(model).__name__}")
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("model has no parameters to train")
    device = parameters[0].device
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    shuffle = torch.Generator().manual_seed(config.seed)

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss = _train_epoch(
            model, train_inputs, train_labels, optimizer, config.batch_size, shuffle, device
        )
        val_loss, val_accuracy = _validate(model, val_inputs, val_labels, device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )

        if val_loss < best_val_loss - 1e-9:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                stopped_early = True
                break

    model.load_state_dict(best_state)
    model.eval()
    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=float(best_val_loss),
        stopped_early=stopped_early,
    )


def _train_epoch(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    shuffle: torch.Generator,
    device: torch.device,
) -> float:
    """One pass over the training split; returns the mean loss over its samples."""
    model.train()
    order = torch.randperm(inputs.shape[0], generator=shuffle)
    total_loss = 0.0

    for start in range(0, order.numel(), batch_size):
        index = order[start : start + batch_size]
        batch_inputs = inputs[index].to(device)
        batch_labels = labels[index].to(device)

        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(batch_inputs), batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * index.numel()

    return total_loss / inputs.shape[0]


def _validate(
    model: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, device: torch.device
) -> tuple[float, float]:
    """Mean cross-entropy and accuracy on a split, with dropout switched off."""
    model.eval()
    total_loss = 0.0
    total_correct = 0

    with torch.no_grad():
        for start in range(0, inputs.shape[0], EVALUATION_BATCH_SIZE):
            batch_inputs = inputs[start : start + EVALUATION_BATCH_SIZE].to(device)
            batch_labels = labels[start : start + EVALUATION_BATCH_SIZE].to(device)
            logits = model(batch_inputs)
            total_loss += float(nn.functional.cross_entropy(logits, batch_labels, reduction="sum"))
            total_correct += int((logits.argmax(dim=1) == batch_labels).sum())

    return total_loss / inputs.shape[0], total_correct / inputs.shape[0]


def _check_tensors(inputs: torch.Tensor, labels: torch.Tensor, *, name: str) -> None:
    """Validate a feature/label pair before training touches it."""
    if inputs.ndim < 2:
        raise ValueError(f"{name}_inputs must be at least 2-D, got shape {tuple(inputs.shape)}")
    if labels.ndim != 1:
        raise ValueError(f"{name}_labels must be 1-D, got shape {tuple(labels.shape)}")
    if inputs.shape[0] != labels.shape[0]:
        raise ValueError(
            f"{name}_inputs and {name}_labels disagree: "
            f"{inputs.shape[0]} rows versus {labels.shape[0]} labels"
        )
    if labels.shape[0] == 0:
        raise ValueError(f"{name} split is empty")
    if labels.dtype != torch.long:
        raise ValueError(f"{name}_labels must be int64, got {labels.dtype}")
    if not torch.isfinite(inputs).all():
        raise ValueError(f"{name}_inputs contains non-finite values")
