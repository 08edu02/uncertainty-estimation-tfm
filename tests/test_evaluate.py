"""Tests for the evaluation layer: hand-checked metrics and honest Nones."""

from __future__ import annotations

import numpy as np
import pytest

from uq.evaluate import (
    MethodReport,
    evaluate_methods,
    evaluate_output,
    evaluate_selective,
    evaluate_sets,
)
from uq.methods import PredictiveOutput


def make_output(probs: np.ndarray, uncertainty: np.ndarray | None = None) -> PredictiveOutput:
    values = np.asarray(probs, dtype=float)
    if uncertainty is None:
        uncertainty = 1.0 - values.max(axis=1)
    return PredictiveOutput(probs=values, uncertainty=uncertainty)


def test_the_metrics_of_a_perfect_prediction_are_the_expected_ones() -> None:
    probs = np.array([[0.99, 0.01], [0.02, 0.98]])
    labels = np.array([0, 1])

    report = evaluate_output(make_output(probs), labels, method="softmax")

    assert report.method == "softmax"
    assert report.metrics["accuracy"] == pytest.approx(1.0)
    assert report.metrics["ece"] == pytest.approx(0.015, abs=1e-6)
    assert report.metrics["nll"] == pytest.approx((-np.log(0.99) - np.log(0.98)) / 2.0, abs=1e-9)
    assert report.metrics["error_auroc"] is None
    assert report.metrics["error_auprc"] is None
    assert report.metrics["aurc"] == pytest.approx(0.0)


def test_the_selective_metrics_are_reported_at_the_requested_coverages() -> None:
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.55, 0.45], [0.51, 0.49]])
    labels = np.array([0, 0, 1, 1])

    report = evaluate_output(make_output(probs), labels, method="softmax", coverages=(0.5,))

    assert "error_at_coverage_0.50" in report.metrics
    assert "error_at_coverage_0.90" not in report.metrics


def test_extra_scores_are_reported_separately_from_the_primary_score() -> None:
    probs = np.array([[0.8, 0.2], [0.4, 0.6], [0.7, 0.3]])
    output = PredictiveOutput(
        probs=probs,
        uncertainty=1.0 - probs.max(axis=1),
        extra={"mutual_information": np.array([0.01, 0.30, 0.02])},
    )

    report = evaluate_output(output, np.array([0, 0, 1]), method="mc_dropout")

    assert set(report.extra_scores) == {"mutual_information"}
    assert "error_auroc" in report.extra_scores["mutual_information"]


def test_a_set_size_extra_is_not_treated_as_an_uncertainty_score() -> None:
    probs = np.array([[0.8, 0.2], [0.4, 0.6]])
    output = PredictiveOutput(
        probs=probs,
        uncertainty=1.0 - probs.max(axis=1),
        extra={"set_size": np.array([1.0, 2.0])},
    )

    report = evaluate_output(output, np.array([0, 1]), method="conformal")

    assert report.extra_scores == {}


def test_sets_are_summarised_with_coverage_size_and_per_class_coverage() -> None:
    sets = np.array([[True, False], [True, True], [False, False], [False, True]])
    labels = np.array([0, 1, 0, 1])

    report = evaluate_sets(sets, labels)

    assert report["coverage"] == pytest.approx(0.75)
    assert report["average_set_size"] == pytest.approx(1.0)
    assert report["share_of_empty_sets"] == pytest.approx(0.25)
    assert report["coverage_class_0"] == pytest.approx(0.5)
    assert report["coverage_class_1"] == pytest.approx(1.0)


def test_a_threshold_fixed_on_validation_is_applied_unchanged_to_test() -> None:
    # Validation has ten samples; answering 90 % of them means the first nine,
    # whose lowest confidence is 0.9, so the threshold is 0.9.
    val_probs = np.array([[0.9, 0.1]] * 9 + [[0.6, 0.4]])
    val_labels = np.zeros(10, dtype=int)
    # Test: two samples reach the threshold and one of them is wrong.
    test_probs = np.array([[0.95, 0.05], [0.9, 0.1], [0.5, 0.5]])
    test_labels = np.array([0, 1, 1])

    report = evaluate_selective(
        make_output(val_probs), val_labels, make_output(test_probs), test_labels, coverages=(0.9,)
    )

    assert report["threshold_0.90"] == pytest.approx(0.9)
    assert report["coverage_at_threshold_0.90"] == pytest.approx(2.0 / 3.0)
    assert report["error_at_threshold_0.90"] == pytest.approx(0.5)


def test_the_achieved_coverage_can_differ_from_the_nominal_one() -> None:
    val_probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.55, 0.45]])
    val_labels = np.zeros(5, dtype=int)
    # Test is more confident than validation, so the same threshold answers
    # more than the nominal 80 %.
    test_probs = np.array([[0.99, 0.01], [0.98, 0.02], [0.97, 0.03], [0.96, 0.04], [0.95, 0.05]])
    test_labels = np.zeros(5, dtype=int)

    report = evaluate_selective(
        make_output(val_probs), val_labels, make_output(test_probs), test_labels, coverages=(0.8,)
    )

    assert report["coverage_at_threshold_0.80"] == pytest.approx(1.0)
    assert report["coverage_at_threshold_0.80"] != pytest.approx(0.8)


def test_every_method_is_evaluated_with_the_same_code() -> None:
    labels = np.array([0, 1, 0, 1])
    outputs = {
        "softmax": make_output(np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])),
        "temperature": make_output(np.array([[0.8, 0.2], [0.3, 0.7], [0.55, 0.45], [0.4, 0.6]])),
    }

    reports = evaluate_methods(outputs, labels)

    assert set(reports) == {"softmax", "temperature"}
    assert all(isinstance(report, MethodReport) for report in reports.values())
    assert reports["softmax"].metrics["accuracy"] == reports["temperature"].metrics["accuracy"]
