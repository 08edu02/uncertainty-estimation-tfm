"""Tests for feature preparation: no leakage, stable shapes, sane ranges."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uq.data.preprocessing import CreditEncoder, images_to_tensor


def make_frame(n_samples: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "sex": rng.integers(1, 3, size=n_samples),
            "education": rng.integers(0, 7, size=n_samples),
            "marriage": rng.integers(0, 4, size=n_samples),
            "age": rng.integers(20, 60, size=n_samples),
            "limit_bal": rng.integers(10_000, 500_000, size=n_samples),
            "pay_0": rng.integers(-2, 9, size=n_samples),
            "default": rng.integers(0, 2, size=n_samples),
        }
    )


def test_the_design_matrix_has_the_expected_width() -> None:
    frame = make_frame()
    encoder = CreditEncoder.fit(frame, np.arange(40))

    n_sexes, n_education_levels, n_marital_states, n_numeric_columns = 2, 7, 4, 3
    n_categorical_columns = n_sexes + n_education_levels + n_marital_states
    assert encoder.input_dim == n_categorical_columns + n_numeric_columns

    transformed = encoder.transform(frame)

    assert transformed.shape == (60, encoder.input_dim)
    assert np.isfinite(transformed).all()


def test_the_training_split_ends_up_with_mean_zero_and_unit_scale() -> None:
    frame = make_frame()
    encoder = CreditEncoder.fit(frame, np.arange(40))

    train_design = encoder.transform(frame.iloc[:40])

    assert np.abs(train_design.mean(axis=0)).max() < 1e-9
    non_constant = encoder.scale > 1.0
    assert np.allclose(train_design.std(axis=0)[non_constant], 1.0)


def test_a_constant_column_is_not_divided_by_zero() -> None:
    frame = make_frame()
    frame["pay_0"] = 0
    encoder = CreditEncoder.fit(frame, np.arange(40))

    transformed = encoder.transform(frame)

    assert np.isfinite(transformed).all()


def test_an_unseen_category_becomes_an_all_zero_block() -> None:
    frame = make_frame()
    encoder = CreditEncoder.fit(frame, np.arange(40))
    unseen = frame.iloc[[0]].copy()
    unseen["sex"] = 9

    transformed = encoder.transform(unseen)
    sex_block = transformed[0, :2]

    standardised_zeros = -encoder.mean[:2] / encoder.scale[:2]
    assert sex_block == pytest.approx(standardised_zeros)
    assert np.isfinite(transformed).all()


def test_an_empty_training_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="train_indices is empty"):
        CreditEncoder.fit(make_frame(), np.array([], dtype=int))


def test_a_frame_without_the_nominal_columns_is_rejected() -> None:
    frame = make_frame().drop(columns=["sex"])

    with pytest.raises(ValueError, match="missing nominal columns"):
        CreditEncoder.fit(frame, np.arange(40))


def test_images_gain_a_channel_and_are_scaled() -> None:
    images = np.arange(2 * 28 * 28, dtype=np.uint8).reshape(2, 28, 28)

    tensor = images_to_tensor(images)

    assert tuple(tensor.shape) == (2, 1, 28, 28)
    assert tensor.dtype.is_floating_point
    assert float(tensor.min()) == pytest.approx(0.0)
    assert float(tensor.max()) == pytest.approx(1.0)


def test_images_outside_the_byte_range_are_rejected() -> None:
    images = np.full((1, 28, 28), 300.0)

    with pytest.raises(ValueError, match=r"images must be in \[0, 255\]"):
        images_to_tensor(images)


def test_a_two_dimensional_image_stack_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be 3-D"):
        images_to_tensor(np.zeros((28, 28), dtype=np.uint8))
