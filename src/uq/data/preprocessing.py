"""Feature preparation, fitted on the training split and only on it.

Two rules drive this module:

* anything learned from the data (category levels, means, standard deviations)
  is fitted on the training split, so validation, calibration and test are
  transformed with numbers the model has never seen;
* the transformation is stored with the encoder, so the exact same numbers can
  be reapplied when a saved model is evaluated later.

Nominal variables (sex, education, marriage) are one-hot encoded. The payment
history columns (``pay_0`` ... ``pay_6``) stay numeric because they are ordinal:
-2 means no consumption, -1 paid in full, 0 revolving credit, 1..9 months of
delay. Treating an ordered delay as a set of unrelated categories would throw
away that order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder

from uq.data import credit

NOMINAL_COLUMNS: tuple[str, ...] = ("sex", "education", "marriage")
IMAGE_SCALE = 255.0


@dataclass(frozen=True)
class CreditEncoder:
    """One-hot encoding plus standardisation, learned on the training rows.

    Attributes
    ----------
    one_hot:
        Encoder fitted on the nominal columns of the training split. An unseen
        category at transform time becomes an all-zero block instead of raising.
    numeric_columns:
        Columns passed through unchanged before standardisation, in order.
    mean, scale:
        Per-column statistics of the assembled training design matrix.
    """

    one_hot: OneHotEncoder
    numeric_columns: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, frame: pd.DataFrame, train_indices: np.ndarray) -> CreditEncoder:
        """Learn the encoding and the scaling from the training rows only.

        Parameters
        ----------
        frame:
            Clean credit frame, with the target column included or not.
        train_indices:
            Positional indices of the training rows.
        """
        columns = [column for column in frame.columns if column != credit.TARGET]
        missing = set(NOMINAL_COLUMNS) - set(columns)
        if missing:
            raise ValueError(f"frame is missing nominal columns: {sorted(missing)}")
        if train_indices.size == 0:
            raise ValueError("train_indices is empty")

        numeric_columns = tuple(column for column in columns if column not in NOMINAL_COLUMNS)
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        one_hot.fit(frame.iloc[train_indices][list(NOMINAL_COLUMNS)])

        design = _assemble(frame, one_hot, numeric_columns)
        train_design = design[train_indices]
        mean = train_design.mean(axis=0)
        scale = train_design.std(axis=0)
        scale[scale == 0.0] = 1.0
        return cls(one_hot=one_hot, numeric_columns=numeric_columns, mean=mean, scale=scale)

    @property
    def input_dim(self) -> int:
        """Number of features the model receives."""
        return int(self.mean.size)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Assemble and standardise ``frame`` with the training statistics."""
        design = _assemble(frame, self.one_hot, self.numeric_columns)
        return (design - self.mean) / self.scale


def _assemble(
    frame: pd.DataFrame, one_hot: OneHotEncoder, numeric_columns: tuple[str, ...]
) -> np.ndarray:
    """Column-block order: one-hot block first, then the numeric columns."""
    encoded = one_hot.transform(frame[list(NOMINAL_COLUMNS)])
    numeric = frame[list(numeric_columns)].to_numpy(dtype=np.float64)
    return np.column_stack([encoded, numeric])


def images_to_tensor(images: np.ndarray) -> torch.Tensor:
    """``(N, 28, 28)`` uint8 images to ``(N, 1, 28, 28)`` floats in ``[0, 1]``.

    MedMNIST returns images without a channel dimension; the CNN expects one.
    """
    values = np.asarray(images)
    if values.ndim != 3:
        raise ValueError(f"images must be 3-D (n_samples, height, width), got {values.shape}")
    if values.size and (values.min() < 0 or values.max() > IMAGE_SCALE):
        raise ValueError(
            f"images must be in [0, {IMAGE_SCALE:.0f}], got [{values.min()}, {values.max()}]"
        )
    return torch.tensor(values, dtype=torch.float32).unsqueeze(1) / IMAGE_SCALE
