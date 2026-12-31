"""Tests for the figure helpers, with cases that can be solved on paper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from uq.figures import (
    available_methods,
    conformal_coverages,
    load_split_sizes,
    mean_ignoring_empty_bins,
    reliability_curve,
    risk_coverage_curve,
)


def test_an_empty_bin_stays_nan_and_the_rest_is_averaged() -> None:
    matrix = np.array([[1.0, np.nan, 2.0], [3.0, np.nan, 4.0]])

    means = mean_ignoring_empty_bins(matrix)

    assert means[0] == pytest.approx(2.0)
    assert np.isnan(means[1])
    assert means[2] == pytest.approx(3.0)


def test_reliability_curve_averages_confidence_and_accuracy_per_bin() -> None:
    archive = {"labels": np.array([0, 1, 1, 0])}
    correct_at_95 = [0.95, 0.05]
    wrong_at_60 = [0.60, 0.40]
    correct_at_60 = [0.40, 0.60]
    wrong_at_85 = [0.15, 0.85]
    probabilities = np.array([correct_at_95, wrong_at_60, correct_at_60, wrong_at_85])

    confidence, accuracy = reliability_curve(archive, probabilities, bins=5)

    bin_from_0_to_20, bin_from_60_to_80, bin_from_80_to_100 = 0, 3, 4
    assert np.isnan(confidence[bin_from_0_to_20])
    assert confidence[bin_from_60_to_80] == pytest.approx(0.60)
    assert accuracy[bin_from_60_to_80] == pytest.approx(0.5)
    assert confidence[bin_from_80_to_100] == pytest.approx(0.90)
    assert accuracy[bin_from_80_to_100] == pytest.approx(0.5)


def test_risk_coverage_starts_at_zero_risk_and_ends_at_the_error_rate() -> None:
    archive = {"labels": np.array([1, 1, 0, 0])}
    correct_at_90 = [0.1, 0.9]
    correct_at_60 = [0.4, 0.6]
    correct_at_70 = [0.7, 0.3]
    wrong_at_80 = [0.2, 0.8]
    probabilities = np.array([correct_at_90, correct_at_60, correct_at_70, wrong_at_80])

    coverages, risks = risk_coverage_curve(archive, probabilities)

    assert coverages[0] == pytest.approx(0.01)
    assert coverages[-1] == pytest.approx(1.0)
    assert risks[0] == pytest.approx(0.0)
    assert risks[-1] == pytest.approx(0.25)


def test_a_model_that_is_always_right_has_zero_risk_at_every_coverage() -> None:
    archive = {"labels": np.array([1, 0, 1])}
    probabilities = np.array([[0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])

    _, risks = risk_coverage_curve(archive, probabilities)

    assert np.allclose(risks, 0.0)


def test_conformal_coverage_reports_global_and_per_class() -> None:
    set_with_only_class_zero = [1, 0]
    set_with_only_class_one = [0, 1]
    archive = {
        "labels": np.array([0, 1]),
        "sets__marginal": np.array([set_with_only_class_zero, set_with_only_class_zero]),
        "sets__class_conditional": np.array([set_with_only_class_zero, set_with_only_class_one]),
    }

    coverage = conformal_coverages(archive)

    assert coverage["marginal"]["global"] == pytest.approx(0.5)
    assert coverage["marginal"]["clase_0"] == pytest.approx(1.0)
    assert coverage["marginal"]["clase_1"] == pytest.approx(0.0)
    assert coverage["mondrian"]["global"] == pytest.approx(1.0)
    assert coverage["mondrian"]["clase_1"] == pytest.approx(1.0)


def test_available_methods_follows_the_display_order() -> None:
    archive = {
        "probabilities__ensemble": np.zeros((2, 2)),
        "probabilities__softmax": np.zeros((2, 2)),
        "labels": np.zeros(2),
    }

    assert available_methods(archive) == ["softmax", "ensemble"]


def test_split_sizes_come_from_the_run_summaries_not_from_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "results" / "runs"
    runs.mkdir(parents=True)
    for scenario in ("credit", "pneumonia"):
        payload = {"data": {"sizes": {"train": 10, "val": 2, "calibration": 3, "test": 5}}}
        (runs / f"{scenario}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("UQ_RESULTS_DIR", str(tmp_path / "results"))
    nonexistent_data_dir = tmp_path / "sin_datos"
    monkeypatch.setenv("UQ_DATA_DIR", str(nonexistent_data_dir))

    sizes = load_split_sizes()

    assert sizes["Crédito"] == [10, 2, 3, 5]
    assert sizes["Imágenes"] == [10, 2, 3, 5]
