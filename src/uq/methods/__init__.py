"""The five uncertainty methods, behind one contract.

Each module answers the same question in a different way, and each returns a
:class:`uq.methods.base.PredictiveOutput`. The evaluation code can therefore
treat them interchangeably, which is the whole point: a difference between two
results is a difference between methods, not between output formats.
"""

from __future__ import annotations

from uq.methods.base import PredictiveOutput, logits_to_probabilities, uncertainty_from_probs
from uq.methods.conformal import (
    ConformalCalibration,
    calibrate_conformal,
    conformal_output,
    conformal_sets,
)
from uq.methods.ensemble import ensemble_output
from uq.methods.mc_dropout import dropout_enabled, mc_dropout_output
from uq.methods.softmax import softmax_output
from uq.methods.temperature import apply_temperature, fit_temperature

__all__ = [
    "ConformalCalibration",
    "PredictiveOutput",
    "apply_temperature",
    "calibrate_conformal",
    "conformal_output",
    "conformal_sets",
    "dropout_enabled",
    "ensemble_output",
    "fit_temperature",
    "logits_to_probabilities",
    "mc_dropout_output",
    "softmax_output",
    "uncertainty_from_probs",
]
