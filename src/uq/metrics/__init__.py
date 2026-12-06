"""Metrics used to compare uncertainty methods.

Every function is pure: arrays in, numbers or dataclasses out. No file access,
no printing, no model knowledge. That keeps them testable with hand-made cases
whose answer can be computed on paper.

The four families mirror the four questions of the thesis: calibration
(:mod:`uq.metrics.calibration`), error detection
(:mod:`uq.metrics.error_detection`), selective classification
(:mod:`uq.metrics.selective`) and conformal prediction
(:mod:`uq.metrics.conformal`).
"""

from __future__ import annotations

from uq.metrics.calibration import (
    BIN_COUNTS,
    ReliabilityCurve,
    brier,
    ece,
    ece_by_bin_count,
    nll,
    reliability_curve,
)
from uq.metrics.conformal import (
    CoverageAtSize,
    average_set_size,
    conformal_quantile,
    coverage_by_calibration_size,
    coverage_by_class,
    empirical_coverage,
    nonconformity_scores,
    per_class_nonconformity_scores,
    prediction_sets,
    share_of_empty_sets,
)
from uq.metrics.decision import (
    CURVE_THRESHOLDS,
    TABLE_THRESHOLDS,
    net_benefit,
    treat_all_net_benefit,
    treat_none_net_benefit,
)
from uq.metrics.error_detection import (
    error_auprc,
    error_auroc,
    predictive_entropy,
)
from uq.metrics.predictions import is_correct, predicted_class, predicted_confidence
from uq.metrics.selective import (
    RiskCoverageCurve,
    SelectiveResult,
    aurc,
    error_at_coverage,
    risk_at_threshold,
    risk_coverage_curve,
    threshold_for_coverage,
)
from uq.metrics.stats import (
    PairedTest,
    bootstrap_values,
    percentile_interval,
    wilcoxon_paired,
)

__all__ = [
    "BIN_COUNTS",
    "CURVE_THRESHOLDS",
    "TABLE_THRESHOLDS",
    "CoverageAtSize",
    "PairedTest",
    "ReliabilityCurve",
    "RiskCoverageCurve",
    "SelectiveResult",
    "aurc",
    "average_set_size",
    "bootstrap_values",
    "brier",
    "conformal_quantile",
    "coverage_by_calibration_size",
    "coverage_by_class",
    "ece",
    "ece_by_bin_count",
    "empirical_coverage",
    "error_at_coverage",
    "error_auprc",
    "error_auroc",
    "is_correct",
    "net_benefit",
    "nll",
    "nonconformity_scores",
    "per_class_nonconformity_scores",
    "percentile_interval",
    "predicted_class",
    "predicted_confidence",
    "prediction_sets",
    "predictive_entropy",
    "reliability_curve",
    "risk_at_threshold",
    "risk_coverage_curve",
    "share_of_empty_sets",
    "threshold_for_coverage",
    "treat_all_net_benefit",
    "treat_none_net_benefit",
    "wilcoxon_paired",
]
