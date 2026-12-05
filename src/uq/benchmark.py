"""Measure how long each uncertainty method takes to answer on this machine.

The benchmark builds models of the same architectures as the experiment and
leaves them untrained: the cost of a forward pass depends on the shapes of the
layers and on the batch size, not on the values of the weights. Training cost is
reported as a multiplier (one training, or one per ensemble member), because
timing the trainings again would measure the machine and not the method.

Every measurement is repeated over a fixed number of batches and summarised by
the median, after discarding a warm-up. The device, the batch size and the
number of batches are written with the result: a latency without them cannot be
compared with anything.
"""

from __future__ import annotations

import platform
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from uq.experiment import MODEL_METHODS, predict_logits
from uq.methods import (
    apply_temperature,
    calibrate_conformal,
    conformal_output,
    ensemble_output,
    mc_dropout_output,
    softmax_output,
)
from uq.metrics.cost import (
    DEFAULT_BATCHES,
    DEFAULT_WARMUP_BATCHES,
    median_seconds,
    seconds_per_case,
)
from uq.models import CNNConfig, build_model

# Applying a temperature costs the same for any positive value; the value itself
# is irrelevant to the measurement.
BENCHMARK_TEMPERATURE = 1.5
SYNTHETIC_SEED = 0


@dataclass(frozen=True)
class BenchmarkConfig:
    """How the latency is measured.

    Attributes
    ----------
    batch_size:
        Samples per forward pass. It changes the latency and therefore is
        reported with it.
    batches:
        Measured batches per method; the median of their times is reported.
    warmup:
        Discarded batches before the measurement.
    """

    batch_size: int = 256
    batches: int = DEFAULT_BATCHES
    warmup: int = DEFAULT_WARMUP_BATCHES

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.batches < 1:
            raise ValueError(f"batches must be at least 1, got {self.batches}")
        if self.warmup < 0:
            raise ValueError(f"warmup must be non-negative, got {self.warmup}")


def benchmark_scenario(
    *,
    scenario: str,
    models: Sequence[str],
    input_dim: int | None,
    ensemble_size: int,
    mc_dropout_passes: int,
    config: BenchmarkConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Measure every applicable method of every model of one scenario.

    Parameters
    ----------
    scenario:
        Name written in the result, for example ``"credit"``.
    models:
        Base models of the scenario, as stored in the run summary.
    input_dim:
        Feature width of the tabular models; ``None`` for the image scenario.
    ensemble_size:
        Members of the ensemble, so that the measured path matches the run.
    mc_dropout_passes:
        Stochastic passes of MC Dropout.
    config:
        Batch size, number of measured batches and warm-up.
    device:
        Where to measure; the GPU when there is one.

    Returns
    -------
    dict
        JSON-ready mapping with the device, the protocol and, per model, its
        parameter count and the timing of each method.
    """
    settings = config or BenchmarkConfig()
    selected = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = _synthetic_inputs(input_dim=input_dim, config=settings, device=selected)
    torch.manual_seed(SYNTHETIC_SEED)

    measured: dict[str, Any] = {
        "scenario": scenario,
        "device": str(selected),
        "device_name": _device_name(selected),
        "torch": torch.__version__,
        "batch_size": settings.batch_size,
        "batches": settings.batches,
        "warmup": settings.warmup,
        "models": {},
    }
    for model_name in models:
        measured["models"][model_name] = _benchmark_model(
            model_name,
            inputs=inputs,
            input_dim=input_dim,
            ensemble_size=ensemble_size,
            mc_dropout_passes=mc_dropout_passes,
            config=settings,
            device=selected,
        )
    return measured


def _benchmark_model(
    model_name: str,
    *,
    inputs: torch.Tensor,
    input_dim: int | None,
    ensemble_size: int,
    mc_dropout_passes: int,
    config: BenchmarkConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Time every method of one model and count its parameters."""
    base = build_model(model_name, input_dim=input_dim, device=device)
    base.eval()
    members = [
        build_model(model_name, input_dim=input_dim, device=device).eval()
        for _ in range(ensemble_size)
    ]

    timings: dict[str, dict[str, float]] = {}
    for method in MODEL_METHODS[model_name]:
        run = _batch_callable(method, base, members, inputs, config, mc_dropout_passes)
        seconds = _time_batch(run, device=device, config=config)
        timings[method] = _timing_record(seconds, batch_size=config.batch_size)

    conformal_run = _conformal_callable(base, inputs)
    seconds = _time_batch(conformal_run, device=device, config=config)
    timings["conformal"] = _timing_record(seconds, batch_size=config.batch_size)

    return {
        "parameters": int(sum(parameter.numel() for parameter in base.parameters())),
        "methods": timings,
    }


def _batch_callable(
    method: str,
    model: nn.Module,
    members: Sequence[nn.Module],
    inputs: torch.Tensor,
    config: BenchmarkConfig,
    mc_dropout_passes: int,
) -> Callable[[], None]:
    """One batch of the production path of ``method``, ready to be timed."""
    if method == "softmax":
        return lambda: softmax_output(predict_logits(model, inputs, batch_size=config.batch_size))
    if method == "temperature":
        return lambda: apply_temperature(
            predict_logits(model, inputs, batch_size=config.batch_size),
            BENCHMARK_TEMPERATURE,
        )
    if method == "mc_dropout":
        return lambda: mc_dropout_output(
            model,
            inputs,
            n_passes=mc_dropout_passes,
            batch_size=config.batch_size,
            seed=SYNTHETIC_SEED,
        )
    if method == "ensemble":
        return lambda: ensemble_output(members, inputs, batch_size=config.batch_size)
    raise ValueError(f"unknown method {method!r}")


def _conformal_callable(model: nn.Module, inputs: torch.Tensor) -> Callable[[], None]:
    """One batch of split conformal: a pass, the probabilities and the sets.

    The calibration is fitted once on the same batch and is not part of the
    measurement: at prediction time the thresholds already exist.
    """
    probs = softmax_output(predict_logits(model, inputs)).probs
    labels = np.arange(probs.shape[0]) % probs.shape[1]
    calibration = calibrate_conformal(probs, labels, conditional=False)

    def run() -> None:
        output = softmax_output(predict_logits(model, inputs))
        conformal_output(output.probs, calibration)

    return run


def _time_batch(
    run: Callable[[], None],
    *,
    device: torch.device,
    config: BenchmarkConfig,
) -> float:
    """Median seconds of one batch, with the device synchronised after each call."""
    _synchronise(device)

    def timed() -> None:
        run()
        _synchronise(device)

    return median_seconds(timed, batches=config.batches, warmup=config.warmup)


def _timing_record(seconds_per_batch: float, *, batch_size: int) -> dict[str, float]:
    """Batch time and time per case, in the units the table uses."""
    per_case = seconds_per_case(seconds_per_batch, batch_size=batch_size)
    return {
        "seconds_per_batch": float(seconds_per_batch),
        "microseconds_per_case": 1e6 * per_case,
    }


def _synthetic_inputs(
    *,
    input_dim: int | None,
    config: BenchmarkConfig,
    device: torch.device,
) -> torch.Tensor:
    """Random tensor of the shape the model receives, on ``device``."""
    generator = torch.Generator().manual_seed(SYNTHETIC_SEED)
    if input_dim is None:
        side = CNNConfig().image_size
        shape = (config.batch_size, 1, side, side)
    else:
        shape = (config.batch_size, input_dim)
    return torch.randn(shape, generator=generator).to(device)


def _synchronise(device: torch.device) -> None:
    """Wait for the GPU, whose calls return before the work is done."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _device_name(device: torch.device) -> str:
    """Name of the device, so that the latency can be attributed to hardware."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or "cpu"
