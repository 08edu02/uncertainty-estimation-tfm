"""Turn a method's output into the numbers that go into the thesis.

Two levels are reported on purpose:

* the **primary score** of every method is ``1 - max(p)``, so the four
  score-based methods are compared on the same footing;
* scores that only one method can offer (mutual information, disagreement) are
  reported separately, as error detectors. That keeps a secondary question
  visible — "does the extra signal beat the plain confidence?" — without
  contaminating the main comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from uq.methods.base import PredictiveOutput
from uq.metrics import (
    aurc,
    average_set_size,
    brier,
    coverage_by_class,
    ece,
    empirical_coverage,
    error_at_coverage,
    error_auprc,
    error_auroc,
    is_correct,
    nll,
    predicted_confidence,
    risk_at_threshold,
    share_of_empty_sets,
    threshold_for_coverage,
)

DEFAULT_COVERAGES: tuple[float, ...] = (0.9, 0.8)


@dataclass(frozen=True)
class MethodReport:
    """Metrics of one method on one split.

    Attributes
    ----------
    method:
        Name used in the tables.
    metrics:
        Accuracy, calibration, error detection and selective classification of
        the primary score. ``None`` where a metric is undefined (for example
        the error AUROC when there is no error).
    extra_scores:
        For each additional score of the method, its error AUROC and AUPRC.
    """

    method: str
    metrics: dict[str, float | None]
    extra_scores: dict[str, dict[str, float | None]] = field(default_factory=dict)


def evaluate_output(
    output: PredictiveOutput,
    labels: np.ndarray,
    *,
    method: str,
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
) -> MethodReport:
    """Compute every metric of one method's output on one split.

    Parameters
    ----------
    output:
        What the method returned.
    labels:
        True integer labels of the same samples.
    method:
        Name to store with the metrics.
    coverages:
        Coverage levels at which the selective error is reported.
    """
    correct = is_correct(output.probs, labels)

    metrics = metrics_from_probabilities(
        output.probs,
        labels,
        uncertainty=output.uncertainty,
        coverages=coverages,
    )

    extra_scores = {
        name: {
            "error_auroc": error_auroc(scores, correct),
            "error_auprc": error_auprc(scores, correct),
        }
        for name, scores in output.extra.items()
        if name != "set_size"
    }
    return MethodReport(method=method, metrics=metrics, extra_scores=extra_scores)


def metrics_from_probabilities(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    uncertainty: np.ndarray | None = None,
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
) -> dict[str, float | None]:
    """The metrics that depend only on probabilities and labels.

    Parameters
    ----------
    probs:
        ``(n_samples, n_classes)`` probabilities.
    labels:
        True integer labels of the same samples.
    uncertainty:
        Score where larger means less certain. When omitted, ``1 - max(p)``,
        which is what the four score-based methods return.
    coverages:
        Coverage levels at which the selective error is reported.

    Notes
    -----
    The bootstrap recomputes these metrics on resampled test rows. Keeping the
    definition in one function means the interval and the point estimate cannot
    drift apart.
    """
    correct = is_correct(probs, labels)
    confidence = predicted_confidence(probs)
    if uncertainty is None:
        uncertainty = 1.0 - confidence

    metrics: dict[str, float | None] = {
        "accuracy": float(np.mean(correct)),
        "ece": ece(probs, labels),
        "brier": brier(probs, labels),
        "nll": nll(probs, labels),
        "error_auroc": error_auroc(uncertainty, correct),
        "error_auprc": error_auprc(uncertainty, correct),
        "aurc": aurc(confidence, correct),
    }
    for coverage in coverages:
        metrics[f"error_at_coverage_{coverage:.2f}"] = error_at_coverage(
            confidence, correct, coverage=coverage
        )
    return metrics


def evaluate_selective(
    val_output: PredictiveOutput,
    val_labels: np.ndarray,
    test_output: PredictiveOutput,
    test_labels: np.ndarray,
    *,
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
) -> dict[str, float | None]:
    """Answer ``coverage`` of the validation samples, then measure that rule on test.

    The threshold is chosen on validation and applied unchanged to test, which
    is the protocol the thesis defends. If test ends up answering a different
    fraction than the nominal one, the achieved ``coverage_at_threshold_*``
    shows it; the nominal label is never trusted on its own.

    Parameters
    ----------
    val_output:
        Method output on the validation split, used only to fix the thresholds.
    val_labels:
        Validation labels, used only to fix the thresholds.
    test_output:
        Method output on the test split.
    test_labels:
        Test labels; this is the only split whose errors are reported.
    coverages:
        Nominal coverage levels at which a threshold is fixed.
    """
    val_confidence = predicted_confidence(val_output.probs)
    test_confidence = predicted_confidence(test_output.probs)
    test_correct = is_correct(test_output.probs, test_labels)

    report: dict[str, float | None] = {}
    for coverage in coverages:
        threshold = threshold_for_coverage(val_confidence, coverage=coverage)
        result = risk_at_threshold(test_confidence, test_correct, threshold=threshold)
        label = f"{coverage:.2f}"
        report[f"threshold_{label}"] = threshold
        report[f"coverage_at_threshold_{label}"] = result.coverage
        report[f"error_at_threshold_{label}"] = result.risk
    return report


def evaluate_sets(sets: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Coverage, size and per-class coverage of a conformal prediction.

    The per-class numbers are reported because the guarantee is marginal: it
    says nothing about a class that may be badly served.
    """
    report = {
        "coverage": empirical_coverage(sets, labels),
        "average_set_size": average_set_size(sets),
        "share_of_empty_sets": share_of_empty_sets(sets),
    }
    for class_index, value in coverage_by_class(sets, labels).items():
        report[f"coverage_class_{class_index}"] = value
    return report


def evaluate_methods(
    outputs: Mapping[str, PredictiveOutput],
    labels: np.ndarray,
    *,
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
) -> dict[str, MethodReport]:
    """Apply :func:`evaluate_output` to every method in ``outputs``."""
    return {
        method: evaluate_output(output, labels, method=method, coverages=coverages)
        for method, output in outputs.items()
    }
