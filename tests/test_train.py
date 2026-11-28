"""Tests for the training loop: learning, determinism and early stopping."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from uq.models import MLPConfig, build_mlp
from uq.train import TrainingConfig, train_model


def two_blobs(n_samples: int = 400, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two well-separated Gaussian clusters, so a small model can learn them."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n_samples)
    centers = np.array([[-2.0, -2.0], [2.0, 2.0]])
    inputs = centers[labels] + rng.normal(scale=0.5, size=(n_samples, 2))
    return (
        torch.tensor(inputs, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


def split_blobs(n_samples: int = 400):
    inputs, labels = two_blobs(n_samples)
    n_train = 320
    return (
        inputs[:n_train],
        labels[:n_train],
        inputs[n_train:],
        labels[n_train:],
    )


def make_model() -> nn.Module:
    return build_mlp(MLPConfig(input_dim=2, hidden_dims=(16,), dropout=0.0))


def make_config(**overrides: object) -> TrainingConfig:
    defaults = {
        "epochs": 30,
        "batch_size": 32,
        "learning_rate": 0.01,
        "patience": 30,
        "seed": 0,
    }
    return TrainingConfig(**{**defaults, **overrides})  # type: ignore[arg-type]


def test_the_model_learns_two_separable_clusters() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    result = train_model(
        make_model, train_inputs, train_labels, val_inputs, val_labels, make_config()
    )

    assert result.history[-1]["val_accuracy"] >= 0.95
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]


def test_the_same_seed_repeats_the_parameters_and_the_history() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    first = train_model(
        make_model, train_inputs, train_labels, val_inputs, val_labels, make_config(seed=3)
    )
    second = train_model(
        make_model, train_inputs, train_labels, val_inputs, val_labels, make_config(seed=3)
    )

    assert first.history == second.history
    for name, parameter in first.model.state_dict().items():
        assert torch.equal(parameter, second.model.state_dict()[name]), name


def test_a_different_seed_produces_different_parameters() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    first = train_model(
        make_model, train_inputs, train_labels, val_inputs, val_labels, make_config(seed=0)
    )
    second = train_model(
        make_model, train_inputs, train_labels, val_inputs, val_labels, make_config(seed=1)
    )

    differs = any(
        not torch.allclose(parameter, second.model.state_dict()[name])
        for name, parameter in first.model.state_dict().items()
    )
    assert differs


def test_a_model_that_cannot_improve_stops_after_the_patience() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    result = train_model(
        make_model,
        train_inputs,
        train_labels,
        val_inputs,
        val_labels,
        make_config(epochs=50, learning_rate=1e-12, patience=2),
    )

    assert result.stopped_early is True
    assert result.best_epoch == 1
    assert len(result.history) == 3


def test_the_history_records_one_entry_per_epoch_that_ran() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    result = train_model(
        make_model, train_inputs, train_labels, val_inputs, val_labels, make_config(epochs=5)
    )

    assert len(result.history) == 5
    assert set(result.history[0]) == {"epoch", "train_loss", "val_loss", "val_accuracy"}
    assert result.stopped_early is False


def test_the_best_validation_state_is_the_one_returned() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()
    rng = np.random.default_rng(0)
    random_labels = torch.tensor(rng.integers(0, 2, size=train_labels.shape[0]))

    result = train_model(
        make_model,
        train_inputs,
        random_labels,
        val_inputs,
        val_labels,
        make_config(epochs=15, learning_rate=0.05, patience=15),
    )

    result.model.eval()
    with torch.no_grad():
        val_loss = float(
            nn.functional.cross_entropy(result.model(val_inputs), val_labels, reduction="mean")
        )

    assert val_loss == pytest.approx(result.best_val_loss, abs=1e-6)
    assert result.best_val_loss == pytest.approx(min(entry["val_loss"] for entry in result.history))
    assert result.model.training is False


def test_configurations_outside_the_valid_range_are_rejected() -> None:
    with pytest.raises(ValueError, match="epochs must be at least 1"):
        TrainingConfig(epochs=0)
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        TrainingConfig(batch_size=0)
    with pytest.raises(ValueError, match="learning_rate must be positive"):
        TrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError, match="weight_decay must be non-negative"):
        TrainingConfig(weight_decay=-0.1)
    with pytest.raises(ValueError, match="patience must be at least 1"):
        TrainingConfig(patience=0)
    with pytest.raises(ValueError, match="seed must be non-negative"):
        TrainingConfig(seed=-1)


def test_mismatched_inputs_and_labels_are_rejected() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    with pytest.raises(ValueError, match="disagree"):
        train_model(
            make_model,
            train_inputs,
            train_labels[:-1],
            val_inputs,
            val_labels,
            make_config(epochs=1),
        )


def test_float_labels_are_rejected() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    with pytest.raises(ValueError, match="must be int64"):
        train_model(
            make_model,
            train_inputs,
            train_labels.float(),
            val_inputs,
            val_labels,
            make_config(epochs=1),
        )


def test_a_one_dimensional_input_is_rejected() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    with pytest.raises(ValueError, match="at least 2-D"):
        train_model(
            make_model,
            train_inputs[:, 0],
            train_labels,
            val_inputs,
            val_labels,
            make_config(epochs=1),
        )


def test_a_factory_that_does_not_return_a_model_is_rejected() -> None:
    train_inputs, train_labels, val_inputs, val_labels = split_blobs()

    with pytest.raises(TypeError, match=r"must return an nn\.Module"):
        train_model(
            lambda: "not a model",  # type: ignore[arg-type,return-value]
            train_inputs,
            train_labels,
            val_inputs,
            val_labels,
            make_config(epochs=1),
        )
