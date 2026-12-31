"""Tests for the EDA summaries, using small hand-made datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uq.eda import summary


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature_a": [1.0, 2.0, 3.0, 4.0],
            "feature_b": [10, 10, 20, 20],
            "group": ["x", "x", "y", "y"],
            "target": [0, 0, 1, 1],
        }
    )


def test_tabular_summary_reports_balance_and_groups(frame: pd.DataFrame) -> None:
    result = summary.tabular_summary(frame, "target", sensitive=("group",), categorical=("group",))

    assert result["n_rows"] == 4
    assert result["n_features"] == 3
    assert result["n_missing_values"] == 0
    assert result["target"]["counts"] == {"0": 2, "1": 2}
    assert result["target"]["positive_rate"] == pytest.approx(0.5)
    assert result["categories"]["group"] == {"x": 2, "y": 2}
    assert result["groups"]["group"]["y"]["positive_rate"] == pytest.approx(1.0)
    assert result["columns"]["feature_a"]["mean"] == pytest.approx(2.5)


def test_tabular_summary_counts_duplicate_feature_rows(frame: pd.DataFrame) -> None:
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    result = summary.tabular_summary(duplicated, "target")

    assert result["n_duplicate_rows"] == 1
    assert result["n_rows"] == 5


def test_tabular_summary_validates_inputs(frame: pd.DataFrame) -> None:
    with pytest.raises(KeyError):
        summary.tabular_summary(frame, "missing_target")
    with pytest.raises(KeyError):
        summary.tabular_summary(frame, "target", sensitive=("missing_group",))


def test_image_summary_reports_shapes_and_rates() -> None:
    images = np.zeros((4, 8, 8), dtype=np.uint8)
    images[2:] = 255
    labels = np.array([0, 0, 1, 1])

    result = summary.image_summary(images, labels, split="test")

    assert result["split"] == "test"
    assert result["n_samples"] == 4
    assert result["shape"] == [4, 8, 8]
    assert result["class_counts"] == {"0": 2, "1": 2}
    assert result["class_rates"]["1"] == pytest.approx(0.5)
    assert result["pixel_max"] == 255
    assert result["pixel_min"] == 0


@pytest.fixture
def images_with_copies() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Images 0, 1 and 3 are identical; so are 4 and 5, with different labels."""
    pixel_values = np.array([7, 7, 1, 7, 9, 9], dtype=np.uint8)
    images = np.repeat(pixel_values, 4).reshape(6, 2, 2)
    labels = np.array([1, 1, 0, 1, 0, 1])
    partitions = {"train": np.array([0, 1, 2]), "val": np.array([3, 4]), "test": np.array([5])}
    return images, labels, partitions


def test_duplicate_image_summary_counts_copies_within_and_across_sets(
    images_with_copies: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]],
) -> None:
    result = summary.duplicate_image_summary(*images_with_copies)

    assert result["n_images"] == 6
    assert result["n_groups"] == 2
    assert result["extra_copies"] == 3
    assert result["groups_with_conflicting_labels"] == 1
    assert result["groups_across_sets"] == 2
    assert result["extra_copies_within_set"] == {"train": 1, "val": 0, "test": 0}
    assert result["groups_shared"] == {"train|val": 1, "val|test": 1}


def test_duplicate_image_summary_without_copies() -> None:
    images = np.arange(3 * 4, dtype=np.uint8).reshape(3, 2, 2)
    result = summary.duplicate_image_summary(
        images, np.array([0, 1, 1]), {"train": np.array([0, 1]), "test": np.array([2])}
    )

    assert result["n_groups"] == 0
    assert result["extra_copies"] == 0
    assert result["groups_shared"] == {}


def test_duplicate_image_summary_only_looks_at_the_given_positions(
    images_with_copies: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]],
) -> None:
    images, labels, _ = images_with_copies
    result = summary.duplicate_image_summary(images, labels, {"train": np.array([0, 2, 4])})

    assert result["n_images"] == 3
    assert result["n_groups"] == 0


def test_duplicate_image_summary_validates_inputs(
    images_with_copies: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]],
) -> None:
    images, labels, partitions = images_with_copies
    with pytest.raises(ValueError, match="disagree"):
        summary.duplicate_image_summary(images, labels[:-1], partitions)
    with pytest.raises(ValueError, match="is in 'train' and 'val'"):
        summary.duplicate_image_summary(
            images, labels, {"train": np.array([0, 1]), "val": np.array([1, 2])}
        )
