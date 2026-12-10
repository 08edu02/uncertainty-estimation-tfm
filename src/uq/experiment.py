"""One experiment: train, apply the five methods, evaluate and aggregate.

The module is the only place where data, models, methods and metrics meet. It is
deliberately sequential and explicit, because the thesis has to defend every
step of this pipeline:

1. load the scenario and build its partition (fixed seed, shared by every model
   seed so that the variability across seeds is training variability only);
2. train the base model with early stopping on validation;
3. produce the five methods' outputs on validation, calibration and test;
4. score every method on test, with the selective threshold fixed on validation
   and the conformal quantile fitted on calibration;
5. aggregate the seeds into mean, standard deviation and the values themselves.

The test split is read here and only here, after every decision is fixed.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from uq.data import credit, pneumonia, splits
from uq.data.preprocessing import CreditEncoder, images_to_tensor
from uq.data.splits import Split, make_credit_split, make_image_split
from uq.evaluate import (
    DEFAULT_COVERAGES,
    MethodReport,
    evaluate_output,
    evaluate_selective,
    evaluate_sets,
)
from uq.methods import (
    PredictiveOutput,
    apply_temperature,
    calibrate_conformal,
    conformal_output,
    conformal_sets,
    ensemble_output,
    fit_temperature,
    mc_dropout_output,
    softmax_output,
)
from uq.methods.temperature import DEFAULT_TEMPERATURE_BOUNDS
from uq.models import build_model
from uq.predictions import save_calibration, save_predictions
from uq.settings import ensure_dir, results_dir
from uq.train import TrainingConfig, TrainingResult, train_model

SCENARIOS: tuple[str, ...] = ("credit", "pneumonia")
PREDICTION_BATCH_SIZE = 512

# Base models of each scenario. The credit scenario runs the MLP as its main
# model and logistic regression as a baseline; images run the CNN. The set
# lives next to the loader because it is a property of the scenario: changing
# it changes what `results/runs` contains.
SCENARIO_MODELS: dict[str, tuple[str, ...]] = {
    "credit": ("mlp", "logistic"),
    "pneumonia": ("cnn",),
}

# Methods each base model can offer. MC Dropout needs a dropout layer; the
# logistic regression has none on purpose, so it is not reported for it instead
# of forcing a mechanism the model does not have.
MODEL_METHODS: dict[str, tuple[str, ...]] = {
    "mlp": ("softmax", "temperature", "mc_dropout", "ensemble"),
    "cnn": ("softmax", "temperature", "mc_dropout", "ensemble"),
    "logistic": ("softmax", "temperature", "ensemble"),
}

# The two conformal variants, mapped to whether the calibration is per class.
# Both are always computed: the comparison between them is the point, not a
# switch to be flipped, and reporting only one would hide which one failed.
CONFORMAL_VARIANTS: dict[str, bool] = {
    "marginal": False,
    "class_conditional": True,
}

# How each conformal variant is labelled in the summary table.
CONFORMAL_TABLE_LABELS: dict[str, str] = {
    "marginal": "conformal",
    "class_conditional": "conformal_mondrian",
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything a run needs, loaded from a YAML file.

    Attributes
    ----------
    scenario:
        ``"credit"`` or ``"pneumonia"``; selects the loader and the model.
    seeds:
        Model seeds. The partition uses ``split_seed`` and is the same for all
        of them, so the spread across seeds is training variability.
    split_seed:
        Seed of the train/validation/calibration/test partition.
    ensemble_size:
        Number of independently trained members of the deep ensemble.
    mc_dropout_passes:
        Stochastic forward passes of MC Dropout.
    alpha:
        Target error rate of split conformal prediction.
    coverages:
        Nominal coverages at which the abstention threshold is fixed.
    training:
        Epochs, batch size, learning rate, weight decay and patience.
    """

    scenario: str
    seeds: tuple[int, ...]
    split_seed: int = 0
    ensemble_size: int = 5
    mc_dropout_passes: int = 50
    alpha: float = 0.1
    coverages: tuple[float, ...] = DEFAULT_COVERAGES
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 8

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}, got {self.scenario!r}")
        if not self.seeds:
            raise ValueError("seeds must name at least one seed")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds contains repeated values: {self.seeds}")
        if self.ensemble_size < 1:
            raise ValueError(f"ensemble_size must be at least 1, got {self.ensemble_size}")
        if self.mc_dropout_passes < 1:
            raise ValueError(f"mc_dropout_passes must be at least 1, got {self.mc_dropout_passes}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        """Read a configuration file and validate it on the way in."""
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"{path} must contain a mapping, got {type(payload).__name__}")

        known = set(cls.__dataclass_fields__)
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f"{path} has unknown keys: {sorted(unknown)}")

        values = dict(payload)
        values["seeds"] = tuple(int(seed) for seed in values.get("seeds", ()))
        values["coverages"] = tuple(
            float(value) for value in values.get("coverages", DEFAULT_COVERAGES)
        )
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        """Plain JSON-ready mapping, for the result file."""
        return {
            "scenario": self.scenario,
            "seeds": list(self.seeds),
            "split_seed": self.split_seed,
            "ensemble_size": self.ensemble_size,
            "mc_dropout_passes": self.mc_dropout_passes,
            "alpha": self.alpha,
            "coverages": list(self.coverages),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "patience": self.patience,
        }

    def training_config(self, seed: int) -> TrainingConfig:
        """Training settings for one model seed."""
        return TrainingConfig(
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            patience=self.patience,
            seed=seed,
        )


@dataclass(frozen=True)
class ScenarioData:
    """Tensors of one scenario, already preprocessed and split.

    Attributes
    ----------
    dataset:
        Name used in the result files.
    models:
        Base models the scenario runs, in the order they are reported. The
        credit scenario runs the MLP and logistic regression; the image
        scenario runs the CNN.
    input_dim:
        Feature width the model receives. It is ``None`` for the CNN, which
        receives images instead of a flat feature vector.
    train, val, calibration, test:
        ``(inputs, labels)`` pairs, inputs already in the shape the model wants.
    sizes:
        Number of samples per split, for the result file.
    positive_rate:
        Share of positive labels per split, which matters when comparing
        accuracies between splits with different prevalence.
    """

    dataset: str
    models: tuple[str, ...]
    input_dim: int | None
    train: tuple[torch.Tensor, torch.Tensor]
    val: tuple[torch.Tensor, torch.Tensor]
    calibration: tuple[torch.Tensor, torch.Tensor]
    test: tuple[torch.Tensor, torch.Tensor]
    sizes: dict[str, int]
    positive_rate: dict[str, float]

    def split(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the ``(inputs, labels)`` pair of a split by name."""
        if name not in ("train", "val", "calibration", "test"):
            raise ValueError(f"unknown split {name!r}")
        return getattr(self, name)


def save_partition(partition: Split, *, dataset: str, seed: int) -> Path:
    """Record the indices of a partition under ``data/splits``.

    The split is rebuilt from the seed on every run, so the file is not an input
    of the chain: it is the record that lets anyone check which rows went into
    each set without running the code. ``data/`` is ignored by git, so this never
    commits the data.
    """
    return splits.save(splits.split_path(dataset, seed), partition, dataset=dataset, seed=seed)


def load_credit_data(*, split_seed: int, device: torch.device) -> ScenarioData:
    """Credit scenario: encode with training statistics, then split."""
    frame = credit.load()
    partition = make_credit_split(frame, seed=split_seed)
    save_partition(partition, dataset=credit.DATASET_NAME, seed=split_seed)
    encoder = CreditEncoder.fit(frame, partition.train)

    design = encoder.transform(frame)
    labels = frame[credit.TARGET].to_numpy(dtype=np.int64)
    return _build_scenario_data(
        dataset=credit.DATASET_NAME,
        models=SCENARIO_MODELS["credit"],
        input_dim=encoder.input_dim,
        design=design,
        labels=labels,
        partition=partition,
        device=device,
    )


def load_pneumonia_data(*, split_seed: int, device: torch.device) -> ScenarioData:
    """Image scenario: pool the official splits, then keep the test intact."""
    images, labels, _ = pneumonia.load_pooled()
    partition = make_image_split(seed=split_seed)
    save_partition(partition, dataset=pneumonia.DATASET_NAME, seed=split_seed)

    tensor = images_to_tensor(images)
    return _build_scenario_data(
        dataset=pneumonia.DATASET_NAME,
        models=SCENARIO_MODELS["pneumonia"],
        input_dim=None,
        design=tensor.numpy(),
        labels=labels,
        partition=partition,
        device=device,
    )


def _build_scenario_data(
    *,
    dataset: str,
    models: tuple[str, ...],
    input_dim: int | None,
    design: np.ndarray,
    labels: np.ndarray,
    partition: Split,
    device: torch.device,
) -> ScenarioData:
    """Turn a design matrix and a partition into the tensors training consumes."""
    if not models:
        raise ValueError("models must name at least one base model")
    unknown = set(models) - set(MODEL_METHODS)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    if design.shape[0] != labels.size:
        raise ValueError(
            f"design and labels disagree: {design.shape[0]} rows versus {labels.size} labels"
        )

    def take(name: str) -> tuple[torch.Tensor, torch.Tensor]:
        indices = getattr(partition, name)
        inputs = torch.tensor(design[indices], dtype=torch.float32, device=device)
        targets = torch.tensor(labels[indices], dtype=torch.long, device=device)
        return inputs, targets

    return ScenarioData(
        dataset=dataset,
        models=models,
        input_dim=input_dim,
        train=take("train"),
        val=take("val"),
        calibration=take("calibration"),
        test=take("test"),
        sizes=partition.sizes(),
        positive_rate={
            name: float(np.mean(labels[getattr(partition, name)]))
            for name in ("train", "val", "calibration", "test")
        },
    )


def choose_device() -> torch.device:
    """Use the GPU when there is one; the result is recorded in the output."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_factory(
    data: ScenarioData, device: torch.device, model_name: str
) -> Callable[[], nn.Module]:
    """Return a callable that builds a fresh model already on ``device``.

    The name is checked here, not inside the callable: a typo has to fail before
    any training starts, not after the seed has been fixed and a model built.
    """
    if model_name not in data.models:
        raise ValueError(f"unknown model {model_name!r}; expected one of {data.models}")
    return lambda: build_model(model_name, input_dim=data.input_dim, device=device)


def predict_logits(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    batch_size: int = PREDICTION_BATCH_SIZE,
) -> np.ndarray:
    """Logits of a whole split, computed in batches with dropout switched off."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")

    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, inputs.shape[0], batch_size):
            batch = inputs[start : start + batch_size]
            chunks.append(model(batch).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def run_seed(config: ExperimentConfig, data: ScenarioData, seed: int) -> dict[str, Any]:
    """Train every base model of the scenario and evaluate their methods.

    Returns a JSON-ready mapping with one block per base model. Each block
    carries the per-method metrics and the training evidence (best epoch,
    validation loss, whether early stopping fired).
    """
    return {
        "seed": seed,
        "models": {
            model_name: _run_model(config, data, seed, model_name) for model_name in data.models
        },
    }


def _run_model(
    config: ExperimentConfig,
    data: ScenarioData,
    seed: int,
    model_name: str,
) -> dict[str, Any]:
    """Train one base model and its ensemble, then score its applicable methods."""
    device = data.train[0].device
    factory = model_factory(data, device, model_name)
    methods = MODEL_METHODS[model_name]

    base = train_model(factory, *data.train, *data.val, config=config.training_config(seed))
    logits_val = predict_logits(base.model, data.val[0])
    logits_calibration = predict_logits(base.model, data.calibration[0])
    logits_test = predict_logits(base.model, data.test[0])
    labels_val = data.val[1].cpu().numpy()
    labels_calibration = data.calibration[1].cpu().numpy()
    labels_test = data.test[1].cpu().numpy()

    outputs_val: dict[str, PredictiveOutput] = {}
    outputs_test: dict[str, PredictiveOutput] = {}

    outputs_val["softmax"] = softmax_output(logits_val)
    outputs_test["softmax"] = softmax_output(logits_test)

    temperature = fit_temperature(logits_val, labels_val)
    outputs_val["temperature"] = apply_temperature(logits_val, temperature)
    outputs_test["temperature"] = apply_temperature(logits_test, temperature)

    if "mc_dropout" in methods:
        outputs_val["mc_dropout"] = mc_dropout_output(
            base.model, data.val[0], n_passes=config.mc_dropout_passes, seed=seed
        )
        outputs_test["mc_dropout"] = mc_dropout_output(
            base.model, data.test[0], n_passes=config.mc_dropout_passes, seed=seed
        )

    members = _train_ensemble(config, factory, data, seed)
    outputs_val["ensemble"] = ensemble_output(members, data.val[0])
    outputs_test["ensemble"] = ensemble_output(members, data.test[0])

    probs_calibration = softmax_output(logits_calibration).probs
    probs_test = outputs_test["softmax"].probs
    save_calibration(
        _calibration_path(config.scenario, seed, model_name),
        labels=labels_calibration,
        probabilities=probs_calibration,
    )
    calibrations = {
        variant: calibrate_conformal(
            probs_calibration, labels_calibration, alpha=config.alpha, conditional=conditional
        )
        for variant, conditional in CONFORMAL_VARIANTS.items()
    }
    outputs_test["conformal"] = conformal_output(probs_test, calibrations["marginal"])
    sets = {
        variant: conformal_sets(probs_test, calibration)
        for variant, calibration in calibrations.items()
    }

    reports = {
        method: _report_to_dict(
            evaluate_output(outputs_test[method], labels_test, method=method),
            evaluate_selective(
                outputs_val[method],
                labels_val,
                outputs_test[method],
                labels_test,
                coverages=config.coverages,
            ),
        )
        for method in methods
    }

    save_predictions(
        _prediction_path(config.scenario, seed, model_name),
        labels=labels_test,
        outputs={method: outputs_test[method] for method in methods},
        conformal_sets=sets,
    )

    low, high = DEFAULT_TEMPERATURE_BOUNDS
    return {
        "temperature": {
            "value": temperature,
            "at_bound": bool(
                np.isclose(temperature, low, rtol=1e-3) or np.isclose(temperature, high, rtol=1e-3)
            ),
        },
        "training": _training_to_dict(base),
        "methods": reports,
        "conformal": {
            variant: {
                "alpha": calibration.alpha,
                "quantiles": [float(value) for value in calibration.quantiles],
                "n_calibration_scores_per_class": [
                    int(value) for value in calibration.class_counts
                ],
                "sets": evaluate_sets(sets[variant], labels_test),
            }
            for variant, calibration in calibrations.items()
        },
    }


def _train_ensemble(
    config: ExperimentConfig,
    factory: Callable[[], nn.Module],
    data: ScenarioData,
    seed: int,
) -> list[nn.Module]:
    """Train the ensemble members with their own seeds, independent of the base.

    ``1000 * (seed + 1) + member`` keeps the members away from the base model's
    seed, so no member is a duplicate of the model behind the other methods.
    """
    members: list[nn.Module] = []
    for member in range(config.ensemble_size):
        member_seed = 1000 * (seed + 1) + member
        result = train_model(
            factory, *data.train, *data.val, config=config.training_config(member_seed)
        )
        members.append(result.model)
    return members


def _report_to_dict(report: MethodReport, selective: dict[str, float | None]) -> dict[str, Any]:
    """Flatten one method's report, keeping ``None`` where a metric is undefined."""
    return {
        "metrics": dict(report.metrics),
        "selective": selective,
        "extra_scores": {name: dict(values) for name, values in report.extra_scores.items()},
    }


def _training_to_dict(result: TrainingResult) -> dict[str, Any]:
    """Training evidence, without the history that would bloat the summary."""
    return {
        "epochs_run": len(result.history),
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "stopped_early": result.stopped_early,
    }


def aggregate_seeds(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean, standard deviation and the raw values of every metric across seeds.

    ``None`` values (a metric that is undefined in some run) are left out of the
    mean and counted in ``n_defined``; they are never replaced by zero, which
    would look like a very good result.
    """
    if not runs:
        raise ValueError("runs is empty")

    model_names = tuple(runs[0]["models"])
    for run in runs:
        if tuple(run["models"]) != model_names:
            raise ValueError(
                f"every run must report the same models, got {tuple(run['models'])} "
                f"and {model_names}"
            )

    return {"models": {name: _aggregate_model(runs, name) for name in model_names}}


def _aggregate_model(runs: Sequence[dict[str, Any]], model_name: str) -> dict[str, Any]:
    """Aggregate one base model across the seeds."""
    blocks = [run["models"][model_name] for run in runs]
    methods = sorted(blocks[0]["methods"])

    return {
        "methods": {
            method: {
                "metrics": _aggregate_mapping(
                    block["methods"][method]["metrics"] for block in blocks
                ),
                "selective": _aggregate_mapping(
                    block["methods"][method]["selective"] for block in blocks
                ),
                "extra_scores": _aggregate_extra_scores(
                    block["methods"][method]["extra_scores"] for block in blocks
                ),
            }
            for method in methods
        },
        "conformal": {
            variant: _aggregate_mapping(block["conformal"][variant]["sets"] for block in blocks)
            for variant in CONFORMAL_VARIANTS
        },
        "conformal_thresholds": _aggregate_conformal_thresholds(blocks),
        "temperature": _aggregate_mapping(
            {"value": block["temperature"]["value"]} for block in blocks
        )["value"],
        "training": _aggregate_mapping(block["training"] for block in blocks),
    }


def _aggregate_conformal_thresholds(blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Thresholds per variant, because they explain what the coverage did.

    The marginal variant has one number; the class-conditional one has as many
    as classes, and the difference between them is the whole mechanism.
    """
    n_classes = len(blocks[0]["conformal"]["class_conditional"]["quantiles"])
    return {
        "marginal": {
            "quantile": summarise_values(
                [block["conformal"]["marginal"]["quantiles"][0] for block in blocks]
            )
        },
        "class_conditional": {
            f"quantile_class_{class_index}": summarise_values(
                [
                    block["conformal"]["class_conditional"]["quantiles"][class_index]
                    for block in blocks
                ]
            )
            for class_index in range(n_classes)
        },
    }


def _aggregate_extra_scores(
    blocks: Sequence[Mapping[str, Mapping[str, float | None]]],
) -> dict[str, dict[str, Any]]:
    """Aggregate the extra scores, whose names can differ between methods."""
    materialised = list(blocks)
    names = sorted({name for block in materialised for name in block})
    return {name: _aggregate_mapping([block[name] for block in materialised]) for name in names}


def _aggregate_mapping(
    blocks: Sequence[Mapping[str, float | None]],
) -> dict[str, dict[str, Any]]:
    """Aggregate every key present in at least one block."""
    materialised = list(blocks)
    keys = sorted({key for block in materialised for key in block})
    aggregated: dict[str, dict[str, Any]] = {}
    for key in keys:
        values = [block.get(key) for block in materialised]
        aggregated[key] = summarise_values(values)
    return aggregated


def summarise_values(values: Sequence[float | None]) -> dict[str, Any]:
    """Mean and standard deviation of the defined values, plus the raw list."""
    defined = [float(value) for value in values if value is not None]
    if not defined:
        return {"mean": None, "std": None, "n_defined": 0, "values": list(values)}

    array = np.asarray(defined, dtype=float)
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "mean": float(array.mean()),
        "std": std,
        "n_defined": int(array.size),
        "values": list(values),
    }


def environment() -> dict[str, str]:
    """Versions of the pieces that could change a number if they changed."""
    versions = {}
    for package in ("torch", "numpy", "pandas", "scikit-learn", "scipy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:  # pragma: no cover - installed by uv
            versions[package] = "unknown"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        **versions,
    }


def _git_commit() -> str:
    """Current commit, or ``"unknown"`` when the code is not in a git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip()


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Run every seed of ``config``, aggregate, write the JSON files and return them."""
    device = choose_device()
    data = (
        load_credit_data(split_seed=config.split_seed, device=device)
        if config.scenario == "credit"
        else load_pneumonia_data(split_seed=config.split_seed, device=device)
    )

    runs = []
    for seed in config.seeds:
        print(f"[{config.scenario}] seed {seed}: training", file=sys.stderr, flush=True)
        run = run_seed(config, data, seed)
        runs.append(run)
        _write_json(_raw_path(config.scenario, seed), run)

    aggregated = {
        "config": config.as_dict(),
        "environment": environment(),
        "device": str(device),
        "data": {
            "dataset": data.dataset,
            "models": list(data.models),
            "input_dim": data.input_dim,
            "sizes": data.sizes,
            "positive_rate": data.positive_rate,
        },
        "seeds": list(config.seeds),
        "aggregate": aggregate_seeds(runs),
    }
    _write_json(_summary_path(config.scenario), aggregated)
    return aggregated


def _raw_path(scenario: str, seed: int) -> Path:
    return ensure_dir(results_dir() / "raw") / f"{scenario}_seed{seed}.json"


def _prediction_path(scenario: str, seed: int, model_name: str) -> Path:
    """Per-case predictions live with the raw output and are not versioned."""
    return (
        ensure_dir(results_dir() / "raw" / "predictions")
        / f"{scenario}_seed{seed}_{model_name}.npz"
    )


def _calibration_path(scenario: str, seed: int, model_name: str) -> Path:
    """Calibration probabilities, also next to the raw output."""
    return (
        ensure_dir(results_dir() / "raw" / "calibration")
        / f"{scenario}_seed{seed}_{model_name}.npz"
    )


def _summary_path(scenario: str) -> Path:
    return ensure_dir(results_dir() / "runs") / f"{scenario}.json"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON with stable formatting, so diffs are readable."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def summarise_table(payload: Mapping[str, Any]) -> pd.DataFrame:
    """One row per base model, method and metric, ready to look at in a notebook.

    Conformal prediction is included as one more method, once per variant: its
    numbers are coverage and set size, not calibration of probabilities, so they
    are read differently, but they belong in the same table.

    Parameters
    ----------
    payload:
        What :func:`run_experiment` returned (or the content of its JSON).
    """
    aggregate = payload["aggregate"]
    rows = []
    for model_name, model_block in aggregate["models"].items():
        for method, block in model_block["methods"].items():
            for metric, summary in block["metrics"].items():
                rows.append(_table_row(model_name, method, metric, summary))
        for variant, label in CONFORMAL_TABLE_LABELS.items():
            for metric, summary in model_block["conformal"][variant].items():
                rows.append(_table_row(model_name, label, metric, summary))
    return pd.DataFrame(rows)


def _table_row(
    model_name: str, method: str, metric: str, summary: Mapping[str, Any]
) -> dict[str, Any]:
    """One row of the summary table."""
    return {
        "model": model_name,
        "method": method,
        "metric": metric,
        "mean": summary["mean"],
        "std": summary["std"],
        "n_defined": summary["n_defined"],
    }
