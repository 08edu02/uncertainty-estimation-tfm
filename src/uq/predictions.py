"""Per-case predictions: the arrays a figure or a bootstrap needs.

The summary in ``results/runs`` keeps means and standard deviations. That is
enough for a table, but not for a reliability diagram, a risk-coverage curve or
a bootstrap interval: all three need one value per test sample. Re-running the
experiment to obtain them again costs GPU time, so every run writes them once,
next to the per-seed JSON, in ``results/raw/predictions`` (not versioned).

The file is a compressed ``.npz`` with a flat namespace:

* ``labels``;
* ``probabilities__<method>``, shape ``(n_samples, n_classes)``;
* ``extra__<method>__<score>``, shape ``(n_samples,)``;
* ``sets__<variant>``, shape ``(n_samples, n_classes)``, boolean.

The calibration split gets its own file, with the probabilities of the base
model only. They are what the conformal thresholds are fitted on, so keeping
them lets the calibration-size analysis subsample the split without retraining.

Flat names keep the file readable with ``numpy.load`` and avoid pickles, which
would tie the archive to the Python version.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uq.methods.base import PredictiveOutput

PROBABILITIES_PREFIX = "probabilities__"
EXTRA_PREFIX = "extra__"
SETS_PREFIX = "sets__"


@dataclass(frozen=True)
class PredictionArchive:
    """Per-case test predictions of one seed and one base model.

    Attributes
    ----------
    labels:
        True test labels, shape ``(n_samples,)``.
    probabilities:
        Method name to ``(n_samples, n_classes)`` probabilities.
    extra_scores:
        Method name to score name to ``(n_samples,)`` values.
    conformal_sets:
        Variant name to boolean ``(n_samples, n_classes)`` prediction sets.
    """

    labels: np.ndarray
    probabilities: dict[str, np.ndarray]
    extra_scores: dict[str, dict[str, np.ndarray]]
    conformal_sets: dict[str, np.ndarray]

    def n_samples(self) -> int:
        """Number of test samples the archive describes."""
        return int(self.labels.size)


def save_predictions(
    path: Path,
    *,
    labels: np.ndarray,
    outputs: Mapping[str, PredictiveOutput],
    conformal_sets: Mapping[str, np.ndarray],
) -> Path:
    """Write the per-case predictions of one run and return the path.

    Parameters
    ----------
    path:
        Destination; the ``.npz`` suffix is added if it is missing.
    labels:
        True test labels.
    outputs:
        Method name to what the method returned on test.
    conformal_sets:
        Variant name to the boolean prediction sets on test.
    """
    labels_array = np.asarray(labels, dtype=np.int64)
    if labels_array.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels_array.shape}")
    n_samples = labels_array.size
    payload: dict[str, np.ndarray] = {"labels": labels_array}

    for method, output in outputs.items():
        probs = np.asarray(output.probs, dtype=np.float32)
        if probs.shape[0] != n_samples:
            raise ValueError(
                f"probabilities of {method!r} have {probs.shape[0]} rows, expected {n_samples}"
            )
        payload[f"{PROBABILITIES_PREFIX}{method}"] = probs
        for name, values in output.extra.items():
            array = np.asarray(values, dtype=np.float32)
            if array.shape != (n_samples,):
                raise ValueError(
                    f"extra[{method!r}][{name!r}] has shape {array.shape}, expected ({n_samples},)"
                )
            payload[f"{EXTRA_PREFIX}{method}__{name}"] = array

    for variant, sets in conformal_sets.items():
        array = np.asarray(sets)
        if array.shape[0] != n_samples:
            raise ValueError(
                f"conformal sets of {variant!r} have {array.shape[0]} rows, expected {n_samples}"
            )
        payload[f"{SETS_PREFIX}{variant}"] = array.astype(bool)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_predictions(path: Path) -> PredictionArchive:
    """Read an archive written by :func:`save_predictions`."""
    with np.load(Path(path)) as data:
        if "labels" not in data:
            raise ValueError(f"{path} has no labels")
        labels = data["labels"]

        probabilities: dict[str, np.ndarray] = {}
        extra_scores: dict[str, dict[str, np.ndarray]] = {}
        conformal_sets: dict[str, np.ndarray] = {}
        for key in data.files:
            if key.startswith(PROBABILITIES_PREFIX):
                probabilities[key[len(PROBABILITIES_PREFIX) :]] = data[key]
            elif key.startswith(EXTRA_PREFIX):
                method, _, score = key[len(EXTRA_PREFIX) :].partition("__")
                if not score:
                    raise ValueError(f"malformed extra score key {key!r} in {path}")
                extra_scores.setdefault(method, {})[score] = data[key]
            elif key.startswith(SETS_PREFIX):
                conformal_sets[key[len(SETS_PREFIX) :]] = data[key]

    return PredictionArchive(
        labels=labels,
        probabilities=probabilities,
        extra_scores=extra_scores,
        conformal_sets=conformal_sets,
    )


@dataclass(frozen=True)
class CalibrationArchive:
    """Calibration-split probabilities of one seed and one base model.

    Attributes
    ----------
    labels:
        True calibration labels, shape ``(n_samples,)``.
    probabilities:
        Softmax probabilities of the base model, shape ``(n_samples, n_classes)``.
    """

    labels: np.ndarray
    probabilities: np.ndarray

    def n_samples(self) -> int:
        """Number of calibration samples the archive describes."""
        return int(self.labels.size)


def save_calibration(
    path: Path,
    *,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> Path:
    """Write the calibration probabilities of one run and return the path.

    Only the base model is stored: the conformal thresholds are fitted on its
    softmax output, and the other methods do not change those thresholds.
    """
    labels_array = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float32)
    if labels_array.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels_array.shape}")
    if probs.ndim != 2 or probs.shape[0] != labels_array.size:
        raise ValueError(
            f"probabilities have shape {probs.shape}, expected ({labels_array.size}, n_classes)"
        )
    if probs.shape[1] < 2:
        raise ValueError(f"probabilities need at least two classes, got {probs.shape[1]}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, labels=labels_array, probabilities=probs)
    return path


def load_calibration(path: Path) -> CalibrationArchive:
    """Read a file written by :func:`save_calibration`."""
    with np.load(Path(path)) as data:
        if "labels" not in data or "probabilities" not in data:
            raise ValueError(f"{path} must contain labels and probabilities")
        return CalibrationArchive(labels=data["labels"], probabilities=data["probabilities"])
