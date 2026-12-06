"""Tests for the per-case prediction archive."""

from __future__ import annotations

import numpy as np
import pytest

from uq.methods.base import PredictiveOutput
from uq.predictions import (
    load_calibration,
    load_predictions,
    save_calibration,
    save_predictions,
)


def fake_outputs(n_samples: int = 4) -> dict[str, PredictiveOutput]:
    probs = np.tile(np.array([[0.7, 0.3]]), (n_samples, 1))
    return {
        "softmax": PredictiveOutput(
            probs=probs,
            uncertainty=1.0 - probs.max(axis=1),
            extra={},
        ),
        "ensemble": PredictiveOutput(
            probs=probs,
            uncertainty=1.0 - probs.max(axis=1),
            extra={"mutual_information": np.linspace(0.0, 0.1, n_samples)},
        ),
    }


def test_the_archive_round_trips_every_array(tmp_path) -> None:
    labels = np.array([0, 1, 0, 1])
    sets = {"marginal": np.array([[1, 0], [1, 1], [1, 0], [1, 1]], dtype=bool)}

    path = save_predictions(
        tmp_path / "run.npz",
        labels=labels,
        outputs=fake_outputs(),
        conformal_sets=sets,
    )
    archive = load_predictions(path)

    assert path.suffix == ".npz"
    assert np.array_equal(archive.labels, labels)
    assert set(archive.probabilities) == {"softmax", "ensemble"}
    assert np.allclose(archive.probabilities["softmax"][:, 0], 0.7, atol=1e-6)
    assert archive.extra_scores["ensemble"]["mutual_information"].shape == (4,)
    assert archive.conformal_sets["marginal"].dtype == bool
    assert archive.n_samples() == 4


def test_a_probability_matrix_with_the_wrong_length_is_rejected(tmp_path) -> None:
    outputs = fake_outputs(n_samples=4)

    with pytest.raises(ValueError, match="expected 3"):
        save_predictions(
            tmp_path / "run.npz",
            labels=np.array([0, 1, 0]),
            outputs=outputs,
            conformal_sets={},
        )


def test_a_prediction_set_with_the_wrong_length_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="expected 4"):
        save_predictions(
            tmp_path / "run.npz",
            labels=np.array([0, 1, 0, 1]),
            outputs=fake_outputs(),
            conformal_sets={"marginal": np.zeros((3, 2), dtype=bool)},
        )


def test_an_archive_without_labels_is_rejected(tmp_path) -> None:
    path = tmp_path / "broken.npz"
    np.savez_compressed(path, probabilities__softmax=np.zeros((2, 2)))

    with pytest.raises(ValueError, match="has no labels"):
        load_predictions(path)


def test_the_calibration_archive_round_trips(tmp_path) -> None:
    labels = np.array([0, 1, 1])
    probabilities = np.array([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])

    path = save_calibration(
        tmp_path / "calibration.npz", labels=labels, probabilities=probabilities
    )
    archive = load_calibration(path)

    assert np.array_equal(archive.labels, labels)
    assert np.allclose(archive.probabilities, probabilities, atol=1e-6)
    assert archive.n_samples() == 3


def test_calibration_probabilities_with_the_wrong_length_are_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"expected \(2, n_classes\)"):
        save_calibration(
            tmp_path / "calibration.npz",
            labels=np.array([0, 1]),
            probabilities=np.zeros((3, 2)),
        )


def test_a_calibration_file_without_probabilities_is_rejected(tmp_path) -> None:
    path = tmp_path / "broken.npz"
    np.savez_compressed(path, labels=np.array([0, 1]))

    with pytest.raises(ValueError, match="must contain labels and probabilities"):
        load_calibration(path)
