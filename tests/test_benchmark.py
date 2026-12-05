"""Tests for the latency benchmark, on a tiny batch and on the CPU."""

from __future__ import annotations

import json

import torch

from uq.benchmark import BenchmarkConfig, benchmark_scenario

TINY = BenchmarkConfig(batch_size=8, batches=2, warmup=1)


def test_the_benchmark_measures_every_applicable_method() -> None:
    measured = benchmark_scenario(
        scenario="credit",
        models=("mlp", "logistic"),
        input_dim=33,
        ensemble_size=2,
        mc_dropout_passes=3,
        config=TINY,
        device=torch.device("cpu"),
    )

    assert measured["batch_size"] == 8
    assert measured["models"]["mlp"]["parameters"] > 0
    assert set(measured["models"]["mlp"]["methods"]) == {
        "softmax",
        "temperature",
        "mc_dropout",
        "ensemble",
        "conformal",
    }
    assert "mc_dropout" not in measured["models"]["logistic"]["methods"]
    for model in measured["models"].values():
        for timing in model["methods"].values():
            assert timing["microseconds_per_case"] >= 0.0
    json.dumps(measured)


def test_the_image_model_is_measured_with_its_own_shape() -> None:
    measured = benchmark_scenario(
        scenario="pneumonia",
        models=("cnn",),
        input_dim=None,
        ensemble_size=1,
        mc_dropout_passes=2,
        config=BenchmarkConfig(batch_size=4, batches=1, warmup=0),
        device=torch.device("cpu"),
    )

    assert measured["models"]["cnn"]["parameters"] > 0
    assert "mc_dropout" in measured["models"]["cnn"]["methods"]
