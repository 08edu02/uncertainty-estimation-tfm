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
    share_of_empty_sets,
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
    confidence = predicted_confidence(output.probs)

    metrics: dict[str, float | None] = {
        "accuracy": float(np.mean(correct)),
        "ece": ece(output.probs, labels),
        "brier": brier(output.probs, labels),
        "nll": nll(output.probs, labels),
        "error_auroc": error_auroc(output.uncertainty, correct),
        "error_auprc": error_auprc(output.uncertainty, correct),
        "aurc": aurc(confidence, correct),
    }
    for coverage in coverages:
        metrics[f"error_at_coverage_{coverage:.2f}"] = error_at_coverage(
            confidence, correct, coverage=coverage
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
