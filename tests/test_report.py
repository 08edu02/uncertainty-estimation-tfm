"""Tests for the tables built from the stored results."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uq.metrics import BIN_COUNTS
from uq.predictions import CalibrationArchive, PredictionArchive
from uq.report import (
    BOOTSTRAP_METRICS,
    SUMMARY_METRICS,
    Table,
    build_scenario_tables,
    calibration_sensitivity_table,
    cost_table,
    decision_table,
    metrics_table,
    subgroup_table,
    to_markdown,
    write_table,
)
from uq.subgroups import Subgroup


def summary(value: float) -> dict:
    return {"mean": value, "std": 0.01, "n_defined": 2, "values": [value, value]}


def fake_payload() -> dict:
    methods = {}
    for method in ("softmax", "ensemble"):
        methods[method] = {
            "metrics": {key: summary(0.5) for key, _ in SUMMARY_METRICS},
            "selective": {
                "threshold_0.90": summary(0.6),
                "coverage_at_threshold_0.90": summary(0.9),
                "error_at_threshold_0.90": summary(0.1),
                "threshold_0.80": summary(0.7),
                "coverage_at_threshold_0.80": summary(0.8),
                "error_at_threshold_0.80": summary(0.12),
            },
            "extra_scores": {},
        }
    conformal = {
        variant: {
            "coverage": summary(0.9),
            "average_set_size": summary(1.2),
            "coverage_class_0": summary(0.95),
            "coverage_class_1": summary(0.5),
            "share_of_empty_sets": summary(0.0),
        }
        for variant in ("marginal", "class_conditional")
    }
    return {
        "seeds": [0, 1],
        "config": {"ensemble_size": 5, "mc_dropout_passes": 50, "alpha": 0.1},
        "aggregate": {"models": {"mlp": {"methods": methods, "conformal": conformal}}},
    }


def fake_cost() -> dict:
    return {
        "device": "cuda",
        "device_name": "NVIDIA GeForce RTX 3090",
        "batch_size": 256,
        "batches": 30,
        "models": {
            "mlp": {
                "methods": {
                    "softmax": {"seconds_per_batch": 0.001, "microseconds_per_case": 4.0},
                    "ensemble": {"seconds_per_batch": 0.005, "microseconds_per_case": 20.0},
                },
            }
        },
    }


def fake_archive() -> PredictionArchive:
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    probs = np.tile(np.array([0.7, 0.3]), (labels.size, 1))
    probs[1::2] = np.array([0.2, 0.8])
    probs[2::4] = np.array([0.4, 0.6])
    return PredictionArchive(
        labels=labels,
        probabilities={"softmax": probs, "ensemble": probs},
        extra_scores={},
        conformal_sets={},
    )


def test_the_tables_are_built_without_touching_the_files(tmp_path) -> None:
    tables = build_scenario_tables(
        fake_payload(),
        {"mlp": [fake_archive(), fake_archive()]},
        n_resamples=5,
    )

    assert [table.name for table in tables] == [
        "metricas",
        "calibracion_bins",
        "bootstrap",
        "selectiva",
        "conforme",
        "pareado",
        "decision",
    ]
    assert list(tables[0].display.columns)[:2] == ["Modelo", "Método"]
    assert "Exactitud" in tables[0].display.columns
    assert "ECE, 15 bins" in tables[1].display.columns
    assert "Intervalo" in tables[2].display.columns
    assert "Umbral 90 %" in tables[3].display.columns
    assert "Tamaño medio" in tables[4].display.columns


def test_the_cost_table_is_added_only_when_the_measurement_exists() -> None:
    archives = {"mlp": [fake_archive(), fake_archive()]}

    without_cost = build_scenario_tables(fake_payload(), archives, n_resamples=5)
    with_cost = build_scenario_tables(
        fake_payload(),
        archives,
        cost=fake_cost(),
        n_resamples=5,
    )

    assert "coste" not in [table.name for table in without_cost]
    assert with_cost[-1].name == "coste"


def test_the_cost_table_puts_the_price_next_to_the_quality() -> None:
    table = cost_table(fake_payload(), fake_cost())
    first = table.display.iloc[0]

    assert first["Modelo y método"] == "MLP · Softmax"
    assert first["Entrenamientos"] == "1"
    assert first["Pasadas"] == "1"
    assert first["Latencia (µs/caso)"] == "4,0"
    assert np.issubdtype(table.raw["latencia_us"].dtype, np.number)


def test_a_method_without_a_measurement_shows_a_dash() -> None:
    cost = fake_cost()
    cost["models"]["mlp"]["methods"].pop("softmax")

    table = cost_table(fake_payload(), cost)

    assert table.display.iloc[0]["Latencia (µs/caso)"] == "—"


def test_the_decision_table_includes_both_references() -> None:
    table = decision_table(fake_payload(), {"mlp": [fake_archive()]})

    methods = set(table.display["Método"])
    assert {"Softmax", "Deep Ensemble", "Derivar a todos", "Derivar a nadie"} <= methods
    softmax = table.display[table.display["Método"] == "Softmax"].iloc[0]
    derive_all = table.display[table.display["Método"] == "Derivar a todos"].iloc[0]
    assert softmax["0,30"] == "0,1429"
    assert derive_all["0,30"] == "-0,0714"


def test_the_csv_keeps_numbers_and_the_markdown_uses_commas(tmp_path) -> None:
    tables = build_scenario_tables(
        fake_payload(),
        {"mlp": [fake_archive(), fake_archive()]},
        n_resamples=5,
    )
    metrics = tables[0]

    assert np.issubdtype(metrics.raw["media"].dtype, np.number)
    text = to_markdown(metrics.display, title="Prueba", note="Una nota.")
    assert "# Prueba" in text
    assert "Una nota." in text
    assert "0,5000" in text


def test_the_csv_round_trips_without_losing_the_fourth_decimal(tmp_path) -> None:
    value = 0.0497496
    table = Table(
        name="decision",
        title="Prueba",
        note=None,
        display=pd.DataFrame({"Valor": [f"{value:.4f}".replace(".", ",")]}),
        raw=pd.DataFrame({"beneficio_neto": [value]}),
    )
    write_table(table, tmp_path / "decision")

    stored = float(pd.read_csv(tmp_path / "decision.csv")["beneficio_neto"].iloc[0])
    assert f"{stored:.4f}" == "0.0497"


def test_a_metric_missing_from_the_summary_is_left_as_a_dash() -> None:
    payload = fake_payload()
    payload["aggregate"]["models"]["mlp"]["methods"]["softmax"]["metrics"].pop("aurc")

    table = metrics_table(payload)

    assert table.display.loc[0, "AURC"] == "—"


def test_seeds_with_different_test_labels_are_rejected() -> None:
    first = fake_archive()
    second = fake_archive()
    second = PredictionArchive(
        labels=second.labels[::-1],
        probabilities=second.probabilities,
        extra_scores={},
        conformal_sets={},
    )

    with pytest.raises(ValueError, match="same test labels"):
        build_scenario_tables(
            fake_payload(),
            {"mlp": [first, second]},
            n_resamples=5,
        )


def test_the_bootstrap_reports_one_row_per_metric_and_method() -> None:
    tables = build_scenario_tables(
        fake_payload(),
        {"mlp": [fake_archive(), fake_archive()]},
        n_resamples=5,
    )
    bootstrap = tables[2].raw

    assert len(bootstrap) == 2 * len(BOOTSTRAP_METRICS)
    assert set(bootstrap["metodo"]) == {"Softmax", "Deep Ensemble"}
    assert (bootstrap["ic_bajo"] <= bootstrap["ic_alto"]).all()


def fake_calibration() -> CalibrationArchive:
    labels = np.array([0, 1] * 6)
    probs = np.tile(np.array([0.6, 0.4]), (labels.size, 1))
    return CalibrationArchive(labels=labels, probabilities=probs)


def test_the_ece_sensitivity_table_has_one_column_per_bin_count() -> None:
    table = calibration_sensitivity_table(fake_payload(), {"mlp": [fake_archive()]})

    expected = [f"ECE, {n_bins} bins" for n_bins in BIN_COUNTS]
    assert [column for column in table.display.columns if column.startswith("ECE,")] == expected
    assert "Rango" in table.display.columns
    assert len(table.display) == 2


def test_the_conformal_size_table_adds_one_column_per_calibration_size() -> None:
    tables = build_scenario_tables(
        fake_payload(),
        {"mlp": [fake_archive(), fake_archive()]},
        calibration_archives={"mlp": [fake_calibration(), fake_calibration()]},
        n_resamples=5,
    )

    table = tables[-1]
    assert table.name == "conforme_tamano"
    assert list(table.display.columns)[:2] == ["Modelo", "Variante"]
    assert "n = 12 (todo)" in table.display.columns
    assert set(table.display["Variante"]) == {
        "Conforme (marginal)",
        "Conforme (Mondrian)",
    }


def fake_subgroup_archive() -> PredictionArchive:
    archive = fake_archive()
    n_samples = archive.labels.size
    marginal = np.zeros((n_samples, 2), dtype=bool)
    marginal[:6, 0] = True
    marginal[6:, 1] = True
    class_conditional = np.zeros((n_samples, 2), dtype=bool)
    class_conditional[6:, :] = True
    return PredictionArchive(
        labels=archive.labels,
        probabilities=archive.probabilities,
        extra_scores={},
        conformal_sets={
            "marginal": marginal,
            "class_conditional": class_conditional,
        },
    )


def fake_subgroups() -> tuple[Subgroup, ...]:
    first = np.zeros(12, dtype=bool)
    first[:6] = True
    second = ~first
    return (
        Subgroup("Prueba", "A", first),
        Subgroup("Prueba", "B", second),
    )


def test_the_subgroup_table_slices_every_metric_by_mask() -> None:
    table = subgroup_table(
        fake_payload(),
        "mlp",
        [fake_subgroup_archive()],
        fake_subgroups(),
    )

    raw = table.raw
    assert table.name == "subgrupos_mlp"
    assert raw["n"].tolist() == [6, 6]
    assert raw["error_softmax"].tolist() == pytest.approx([1 / 6, 2 / 6])
    assert raw["ece_softmax"].tolist() == pytest.approx([0.3, 0.35])
    assert raw["auroc_softmax"].tolist() == pytest.approx([1.0, 1.0])
    assert raw["cobertura_marginal"].tolist() == pytest.approx([0.5, 0.5])
    assert raw["cobertura_class_conditional"].tolist() == pytest.approx([0.0, 1.0])
    assert raw["vacios_class_conditional"].tolist() == pytest.approx([1.0, 0.0])
    assert table.display["Subgrupo"].tolist() == ["Prueba: A", "Prueba: B"]
    assert table.display["Error softmax"].tolist() == ["0,1667", "0,3333"]


def test_the_subgroup_tables_are_added_one_per_model() -> None:
    tables = build_scenario_tables(
        fake_payload(),
        {"mlp": [fake_subgroup_archive(), fake_subgroup_archive()]},
        subgroups=fake_subgroups(),
        n_resamples=5,
    )

    assert tables[-1].name == "subgrupos_mlp"
    assert tables[-1].title.endswith("MLP")


def test_a_subgroup_with_a_mask_of_the_wrong_size_is_rejected() -> None:
    mask = np.ones(3, dtype=bool)

    with pytest.raises(ValueError, match="mask shape"):
        subgroup_table(
            fake_payload(),
            "mlp",
            [fake_subgroup_archive()],
            [Subgroup("Prueba", "A", mask)],
        )


def test_a_subgroup_mask_must_be_boolean() -> None:
    mask = np.ones(12, dtype=int)

    with pytest.raises(ValueError, match="boolean"):
        subgroup_table(
            fake_payload(),
            "mlp",
            [fake_subgroup_archive()],
            [Subgroup("Prueba", "A", mask)],
        )
