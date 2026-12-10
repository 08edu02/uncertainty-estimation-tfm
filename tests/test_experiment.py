"""Tests for the experiment layer: configuration, aggregation and honest Nones."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from uq.data import splits
from uq.data.splits import Split
from uq.experiment import (
    ExperimentConfig,
    _build_scenario_data,
    aggregate_seeds,
    model_factory,
    save_partition,
    summarise_values,
)

METHODS = ("softmax", "temperature", "mc_dropout", "ensemble")


def write_config(tmp_path, **overrides):
    values = {
        "scenario": "credit",
        "seeds": [0, 1],
        "ensemble_size": 2,
        "mc_dropout_passes": 4,
        "alpha": 0.1,
        "coverages": [0.9],
        "epochs": 2,
        "batch_size": 8,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "patience": 2,
    }
    values.update(overrides)
    lines = []
    for key, value in values.items():
        if isinstance(value, list):
            rendered = "[" + ", ".join(str(item) for item in value) + "]"
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    path = tmp_path / "config.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_yaml_file_is_read_into_a_validated_configuration(tmp_path) -> None:
    config = ExperimentConfig.from_yaml(write_config(tmp_path))

    assert config.scenario == "credit"
    assert config.seeds == (0, 1)
    assert config.coverages == (0.9,)
    assert config.training_config(seed=7).seed == 7


def test_an_unknown_key_is_rejected_instead_of_being_silently_ignored(tmp_path) -> None:
    path = write_config(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + "epochs_mistyped: 10\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown keys"):
        ExperimentConfig.from_yaml(path)


def test_an_unknown_scenario_is_rejected() -> None:
    with pytest.raises(ValueError, match="scenario must be one of"):
        ExperimentConfig(scenario="tabular", seeds=(0,))


def test_repeated_seeds_are_rejected() -> None:
    with pytest.raises(ValueError, match="repeated values"):
        ExperimentConfig(scenario="credit", seeds=(0, 0))


def test_an_alpha_outside_the_open_interval_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
        ExperimentConfig(scenario="credit", seeds=(0,), alpha=1.0)


def test_summarise_values_ignores_nones_instead_of_counting_them_as_zero() -> None:
    summary = summarise_values([0.5, None, 0.7])

    assert summary["mean"] == pytest.approx(0.6)
    assert summary["n_defined"] == 2
    assert summary["values"] == [0.5, None, 0.7]


def test_a_metric_undefined_in_every_seed_stays_none() -> None:
    summary = summarise_values([None, None])

    assert summary == {"mean": None, "std": None, "n_defined": 0, "values": [None, None]}


def test_one_defined_value_has_zero_spread() -> None:
    summary = summarise_values([0.25])

    assert summary["mean"] == pytest.approx(0.25)
    assert summary["std"] == pytest.approx(0.0)


def test_the_standard_deviation_is_the_sample_one() -> None:
    summary = summarise_values([1.0, 3.0])

    # Sample standard deviation of two values is |a - b| / sqrt(2).
    assert summary["std"] == pytest.approx(2.0 / np.sqrt(2.0))


def fake_run(seed: int, *, accuracy: float, auroc: float | None) -> dict:
    """A run shaped like the one ``run_seed`` returns, with chosen numbers."""
    metrics = {"accuracy": accuracy, "error_auroc": auroc, "ece": 0.05}
    return {
        "seed": seed,
        "models": {
            model_name: {
                "temperature": {"value": 1.5, "at_bound": False},
                "training": {
                    "epochs_run": 10,
                    "best_epoch": 4,
                    "best_val_loss": 0.3,
                    "stopped_early": True,
                },
                "methods": {
                    method: {
                        "metrics": dict(metrics),
                        "selective": {"threshold_0.90": 0.7, "coverage_at_threshold_0.90": 0.9},
                        "extra_scores": {"mutual_information": {"error_auroc": 0.6}},
                    }
                    for method in METHODS
                },
                "conformal": {
                    "marginal": {
                        "alpha": 0.1,
                        "quantiles": [0.5, 0.5],
                        "n_calibration_scores_per_class": [80, 20],
                        "sets": {"coverage": 0.9, "average_set_size": 1.2},
                    },
                    "class_conditional": {
                        "alpha": 0.1,
                        "quantiles": [0.6, 0.4],
                        "n_calibration_scores_per_class": [80, 20],
                        "sets": {"coverage": 0.9, "average_set_size": 1.5},
                    },
                },
            }
            for model_name in ("mlp", "logistic")
        },
    }


def test_aggregation_averages_the_seeds_and_keeps_the_raw_values() -> None:
    runs = [
        fake_run(0, accuracy=0.80, auroc=0.60),
        fake_run(1, accuracy=0.90, auroc=0.70),
    ]

    aggregated = aggregate_seeds(runs)

    mlp = aggregated["models"]["mlp"]
    accuracy = mlp["methods"]["softmax"]["metrics"]["accuracy"]

    assert accuracy["mean"] == pytest.approx(0.85)
    assert accuracy["std"] == pytest.approx(0.05 * np.sqrt(2.0))
    assert accuracy["values"] == [0.80, 0.90]
    assert mlp["conformal"]["marginal"]["average_set_size"]["mean"] == pytest.approx(1.2)
    assert mlp["conformal"]["class_conditional"]["average_set_size"]["mean"] == pytest.approx(1.5)
    assert mlp["conformal_thresholds"]["marginal"]["quantile"]["mean"] == pytest.approx(0.5)
    assert mlp["conformal_thresholds"]["class_conditional"]["quantile_class_1"][
        "mean"
    ] == pytest.approx(0.4)


def test_every_base_model_is_aggregated_separately() -> None:
    runs = [fake_run(0, accuracy=0.80, auroc=0.60)]

    aggregated = aggregate_seeds(runs)

    assert set(aggregated["models"]) == {"mlp", "logistic"}
    assert aggregated["models"]["logistic"]["methods"]["softmax"]["metrics"]["accuracy"][
        "mean"
    ] == pytest.approx(0.80)


def test_runs_with_different_models_cannot_be_aggregated() -> None:
    first = fake_run(0, accuracy=0.80, auroc=0.60)
    second = fake_run(1, accuracy=0.90, auroc=0.70)
    second["models"].pop("logistic")

    with pytest.raises(ValueError, match="same models"):
        aggregate_seeds([first, second])


def test_a_metric_defined_in_one_seed_only_is_not_averaged_over_the_others() -> None:
    runs = [
        fake_run(0, accuracy=0.80, auroc=None),
        fake_run(1, accuracy=0.90, auroc=0.70),
    ]

    aggregated = aggregate_seeds(runs)

    auroc = aggregated["models"]["mlp"]["methods"]["softmax"]["metrics"]["error_auroc"]

    assert auroc["mean"] == pytest.approx(0.70)
    assert auroc["n_defined"] == 1


def test_a_split_with_mismatched_labels_is_rejected() -> None:
    split = Split(
        train=np.array([0, 1]),
        val=np.array([2]),
        calibration=np.array([3]),
        test=np.array([4]),
    )

    with pytest.raises(ValueError, match="design and labels disagree"):
        _build_scenario_data(
            dataset="toy",
            models=("mlp",),
            input_dim=2,
            design=np.zeros((5, 2)),
            labels=np.zeros(4, dtype=int),
            partition=split,
            device=torch.device("cpu"),
        )


def test_the_partition_is_recorded_under_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UQ_DATA_DIR", str(tmp_path))
    partition = Split(
        train=np.array([0, 1]),
        val=np.array([2]),
        calibration=np.array([3]),
        test=np.array([4, 5]),
    )

    path = save_partition(partition, dataset="credit_default", seed=3)

    assert path.name == "credit_default_seed3.json"
    assert path.parent.name == "splits"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["dataset"] == "credit_default"
    assert payload["seed"] == 3
    assert payload["sizes"] == {"train": 2, "val": 1, "calibration": 1, "test": 2}
    # The file reads back into the same partition.
    assert splits.load(path).as_dict() == partition.as_dict()


def test_the_tensors_of_each_split_come_from_its_own_indices() -> None:
    split = Split(
        train=np.array([0, 1]),
        val=np.array([2]),
        calibration=np.array([3]),
        test=np.array([4]),
    )
    design = np.arange(10, dtype=float).reshape(5, 2)
    labels = np.array([0, 1, 0, 1, 1])

    data = _build_scenario_data(
        dataset="toy",
        models=("mlp",),
        input_dim=2,
        design=design,
        labels=labels,
        partition=split,
        device=torch.device("cpu"),
    )

    assert data.train[0].tolist() == [[0.0, 1.0], [2.0, 3.0]]
    assert data.train[1].tolist() == [0, 1]
    assert data.test[0].tolist() == [[8.0, 9.0]]
    assert data.sizes == {"train": 2, "val": 1, "calibration": 1, "test": 1}


def test_an_unknown_model_is_rejected() -> None:
    split = Split(
        train=np.array([0, 1]),
        val=np.array([2]),
        calibration=np.array([3]),
        test=np.array([4]),
    )
    data = _build_scenario_data(
        dataset="toy",
        models=("mlp",),
        input_dim=2,
        design=np.zeros((5, 2)),
        labels=np.zeros(5, dtype=int),
        partition=split,
        device=torch.device("cpu"),
    )

    with pytest.raises(ValueError, match="unknown model"):
        model_factory(data, torch.device("cpu"), "transformer")


def test_an_unknown_model_name_is_rejected_when_building_the_data() -> None:
    split = Split(
        train=np.array([0, 1]),
        val=np.array([2]),
        calibration=np.array([3]),
        test=np.array([4]),
    )

    with pytest.raises(ValueError, match="unknown models"):
        _build_scenario_data(
            dataset="toy",
            models=("transformer",),
            input_dim=2,
            design=np.zeros((5, 2)),
            labels=np.zeros(5, dtype=int),
            partition=split,
            device=torch.device("cpu"),
        )
