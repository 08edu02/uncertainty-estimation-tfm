"""Tables generated from the stored results.

Every number under ``results/tables`` is computed here from ``results/runs`` and
``results/raw/predictions``. Nothing is copied by hand and nothing is read from
the thesis, so a table can always be traced back to the run that produced it.

The tables are written twice: ``.csv`` with raw numbers and dot decimals, for
plotting and for another script; ``.md`` with comma decimals and the layout of
the thesis, for pasting into the document.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from uq.evaluate import metrics_from_probabilities
from uq.metrics import (
    BIN_COUNTS,
    average_set_size,
    bootstrap_values,
    coverage_by_calibration_size,
    ece,
    ece_by_bin_count,
    empirical_coverage,
    error_auroc,
    is_correct,
    percentile_interval,
    share_of_empty_sets,
)
from uq.metrics.cost import method_cost
from uq.metrics.decision import TABLE_THRESHOLDS, net_benefit, treat_all_net_benefit
from uq.metrics.stats import wilcoxon_paired
from uq.predictions import (
    CalibrationArchive,
    PredictionArchive,
    load_calibration,
    load_predictions,
)
from uq.settings import results_dir
from uq.subgroups import Subgroup

MODEL_ORDER: tuple[str, ...] = ("mlp", "logistic", "cnn")
MODEL_LABELS: dict[str, str] = {
    "mlp": "MLP",
    "logistic": "Regresión logística",
    "cnn": "CNN",
}

METHOD_ORDER: tuple[str, ...] = ("softmax", "temperature", "mc_dropout", "ensemble")
METHOD_LABELS: dict[str, str] = {
    "softmax": "Softmax",
    "temperature": "Temperature scaling",
    "mc_dropout": "MC Dropout",
    "ensemble": "Deep Ensemble",
}

CONFORMAL_ORDER: tuple[str, ...] = ("marginal", "class_conditional")
CONFORMAL_LABELS: dict[str, str] = {
    "marginal": "Conforme (marginal)",
    "class_conditional": "Conforme (Mondrian)",
}

SUMMARY_METRICS: tuple[tuple[str, str], ...] = (
    ("accuracy", "Exactitud"),
    ("ece", "ECE"),
    ("brier", "Brier"),
    ("nll", "NLL"),
    ("error_auroc", "AUROC de errores"),
    ("aurc", "AURC"),
    ("error_at_coverage_0.90", "Error con cobertura 90 %"),
    ("error_at_coverage_0.80", "Error con cobertura 80 %"),
)

BOOTSTRAP_METRICS: tuple[tuple[str, str], ...] = (
    ("accuracy", "Exactitud"),
    ("ece", "ECE"),
    ("brier", "Brier"),
    ("nll", "NLL"),
    ("error_auroc", "AUROC de errores"),
    ("aurc", "AURC"),
)

PAIRED_METRICS: tuple[tuple[str, str], ...] = (
    ("ece", "ECE"),
    ("error_auroc", "AUROC de errores"),
)

PAIRED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("temperature", "softmax", "Escalado de temperatura - softmax"),
    ("mc_dropout", "softmax", "MC Dropout - softmax"),
    ("ensemble", "softmax", "Ensemble - softmax"),
)

CONFORMAL_SIZE_GRID: tuple[int, ...] = (100, 250, 500, 1000, 2000)

CONFORMAL_SUBSAMPLES_PER_SIZE = 50


@dataclass(frozen=True)
class Table:
    """One table, ready to be written.

    Attributes
    ----------
    name:
        File stem, for example ``metricas``.
    title:
        Heading of the Markdown version.
    note:
        Sentence under the heading that says what the numbers mean.
    display:
        Formatted frame, with Spanish labels and comma decimals.
    raw:
        Numeric frame, one row per value, for the CSV.
    """

    name: str
    title: str
    note: str
    display: pd.DataFrame
    raw: pd.DataFrame


def load_summary(scenario: str, *, directory: Path | None = None) -> dict:
    """Read ``results/runs/<scenario>.json``."""
    path = (directory or results_dir() / "runs") / f"{scenario}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_archives(
    scenario: str,
    payload: Mapping,
    *,
    directory: Path | None = None,
) -> dict[str, list[PredictionArchive]]:
    """Load the per-case predictions of every base model and seed."""
    base = directory if directory is not None else results_dir() / "raw" / "predictions"
    archives: dict[str, list[PredictionArchive]] = {}
    for model_name in payload["aggregate"]["models"]:
        archives[model_name] = [
            load_predictions(base / f"{scenario}_seed{seed}_{model_name}.npz")
            for seed in payload["seeds"]
        ]
    return archives


def load_calibration_archives(
    scenario: str,
    payload: Mapping,
    *,
    directory: Path | None = None,
) -> dict[str, list[CalibrationArchive]]:
    """Load the calibration-split probabilities of every base model and seed.

    They are written by ``scripts/run_experiment.py`` next to the test
    predictions. Only the sensitivity analysis needs them; the rest of the
    tables work from the aggregated JSON.
    """
    base = directory if directory is not None else results_dir() / "raw" / "calibration"
    archives: dict[str, list[CalibrationArchive]] = {}
    for model_name in payload["aggregate"]["models"]:
        archives[model_name] = [
            load_calibration(base / f"{scenario}_seed{seed}_{model_name}.npz")
            for seed in payload["seeds"]
        ]
    return archives


def load_cost(scenario: str, *, directory: Path | None = None) -> dict | None:
    """Read ``results/cost/<scenario>.json``, or ``None`` when it was not measured."""
    path = (directory or results_dir() / "cost") / f"{scenario}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_scenario_tables(
    payload: Mapping,
    archives: Mapping[str, Sequence[PredictionArchive]],
    *,
    cost: Mapping | None = None,
    calibration_archives: Mapping[str, Sequence[CalibrationArchive]] | None = None,
    subgroups: Sequence[Subgroup] | None = None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> list[Table]:
    """Build the tables of one scenario.

    The cost table is added only when its measurements exist, so a clone without
    ``results/cost`` can still rebuild every other table. The conformal
    sensitivity table is added only when the calibration split was stored. The
    subgroup tables are added only when the masks are passed, one per model.
    """
    tables = [
        metrics_table(payload),
        calibration_sensitivity_table(payload, archives),
        bootstrap_table(
            payload,
            archives,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        ),
        selective_table(payload),
        conformal_table(payload),
        paired_table(payload),
        decision_table(payload, archives),
    ]
    if cost is not None:
        tables.append(cost_table(payload, cost))
    if calibration_archives is not None:
        tables.append(conformal_size_table(payload, calibration_archives, archives, seed=seed))
    if subgroups is not None:
        for model_name, _ in _models(payload):
            tables.append(subgroup_table(payload, model_name, archives[model_name], subgroups))
    return tables


def metrics_table(payload: Mapping) -> Table:
    """Accuracy, calibration and selective error of every method, mean and spread."""
    rows = []
    for model_name, block in _models(payload):
        for method in _methods(block):
            metrics = block["methods"][method]["metrics"]
            for key, label in SUMMARY_METRICS:
                summary = metrics.get(key)
                if summary is None:
                    continue
                rows.append(
                    {
                        "modelo": MODEL_LABELS.get(model_name, model_name),
                        "metodo": METHOD_LABELS.get(method, method),
                        "metrica": label,
                        "media": summary["mean"],
                        "desviacion": summary["std"],
                        "n_semillas": summary["n_defined"],
                    }
                )
    raw = pd.DataFrame(rows)
    display = _pivot(
        raw,
        index=("modelo", "metodo"),
        columns="metrica",
        values=("media", "desviacion"),
        order=[label for _, label in SUMMARY_METRICS],
    ).rename(columns={"modelo": "Modelo", "metodo": "Método"})
    return Table(
        name="metricas",
        title="Calibración, detección de errores y clasificación selectiva",
        note=(
            "Media y desviación estándar entre las cinco semillas. La temperatura, "
            "el umbral de abstención y el cuantil conforme se fijaron antes de mirar "
            "el conjunto de prueba. El error a cobertura fija se lee sobre la curva "
            "riesgo-cobertura de prueba; la tabla selectiva usa, en cambio, el umbral "
            "fijado en validación y mide la cobertura que alcanza en prueba."
        ),
        display=display,
        raw=raw,
    )


def calibration_sensitivity_table(
    payload: Mapping,
    archives: Mapping[str, Sequence[PredictionArchive]],
) -> Table:
    """ECE recomputed with 10, 15, 20 and 30 bins, mean across seeds."""
    rows = []
    for model_name, block in _models(payload):
        model_archives = archives[model_name]
        for method in _methods(block):
            per_seed = [
                ece_by_bin_count(archive.probabilities[method], archive.labels)
                for archive in model_archives
            ]
            values = {
                n_bins: float(np.mean([seed[n_bins] for seed in per_seed])) for n_bins in BIN_COUNTS
            }
            row = {
                "modelo": MODEL_LABELS.get(model_name, model_name),
                "metodo": METHOD_LABELS.get(method, method),
            }
            row.update({f"ece_{n_bins}": values[n_bins] for n_bins in BIN_COUNTS})
            row["rango"] = max(values.values()) - min(values.values())
            rows.append(row)

    raw = pd.DataFrame(rows)
    display = raw[["modelo", "metodo"]].copy()
    for n_bins in BIN_COUNTS:
        display[f"ECE, {n_bins} bins"] = [_format(value) for value in raw[f"ece_{n_bins}"]]
    display["Rango"] = [_format(value) for value in raw["rango"]]
    display = display.rename(columns={"modelo": "Modelo", "metodo": "Método"})
    return Table(
        name="calibracion_bins",
        title="Sensibilidad del ECE al número de bins",
        note=(
            "El ECE se recalcula con 10, 15, 20 y 30 bins sobre las mismas "
            "predicciones de prueba; cada celda es la media de las cinco semillas. "
            "«Rango» es la diferencia entre el mayor y el menor de los cuatro "
            "valores: mide cuánto depende la cifra del número de bins."
        ),
        display=display,
        raw=raw,
    )


def bootstrap_table(
    payload: Mapping,
    archives: Mapping[str, Sequence[PredictionArchive]],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Table:
    """Mean across seeds and its 95 % bootstrap interval on the test split.

    The resampling is shared by the seeds of a method: for each resample the
    metric is computed on every seed and then averaged. The interval therefore
    describes the sampling noise of the test set for the averaged method; the
    spread between seeds is reported separately in :func:`metrics_table`.
    """
    rows = []
    for model_name, block in _models(payload):
        model_archives = archives[model_name]
        labels = model_archives[0].labels
        for other in model_archives[1:]:
            if not np.array_equal(labels, other.labels):
                raise ValueError(
                    f"{model_name}: the seeds do not share the same test labels; "
                    "the bootstrap would compare different samples"
                )

        for method in _methods(block):
            probabilities = [archive.probabilities[method] for archive in model_archives]
            _, values = _bootstrap_values(
                probabilities,
                labels,
                n_resamples=n_resamples,
                seed=seed,
            )
            summary = block["methods"][method]["metrics"]
            for index, (key, label) in enumerate(BOOTSTRAP_METRICS):
                low, high = percentile_interval(values[:, index], confidence=confidence)
                rows.append(
                    {
                        "modelo": MODEL_LABELS.get(model_name, model_name),
                        "metodo": METHOD_LABELS.get(method, method),
                        "metrica": label,
                        "media_semillas": summary[key]["mean"],
                        "ic_bajo": low,
                        "ic_alto": high,
                        "nivel": confidence,
                        "n_remuestreos": int(values.shape[0]),
                    }
                )
    raw = pd.DataFrame(rows)
    display = _bootstrap_display(raw)
    return Table(
        name="bootstrap",
        title="Intervalos de confianza por bootstrap sobre el conjunto de prueba",
        note=(
            f"Media entre semillas e intervalo percentil al {confidence * 100:.0f} % de "
            f"{n_resamples} remuestreos del conjunto de prueba. El intervalo "
            "describe el ruido de muestreo de la prueba; la variabilidad entre "
            "semillas aparece en la tabla de métricas."
        ),
        display=display,
        raw=raw,
    )


def selective_table(payload: Mapping) -> Table:
    """Threshold fixed on validation and what it achieved on test."""
    rows = []
    for model_name, block in _models(payload):
        for method in _methods(block):
            selective = block["methods"][method]["selective"]
            for coverage in _coverages(selective):
                label = f"{coverage:.2f}"
                rows.append(
                    {
                        "modelo": MODEL_LABELS.get(model_name, model_name),
                        "metodo": METHOD_LABELS.get(method, method),
                        "cobertura_nominal": coverage,
                        "umbral": selective[f"threshold_{label}"]["mean"],
                        "cobertura_alcanzada": selective[f"coverage_at_threshold_{label}"]["mean"],
                        "error": selective[f"error_at_threshold_{label}"]["mean"],
                    }
                )
    raw = pd.DataFrame(rows)
    display = _selective_display(raw)
    return Table(
        name="selectiva",
        title="Clasificación selectiva: umbral fijado en validación y medido en prueba",
        note=(
            "El umbral se elige en validación para responder a la cobertura "
            "nominal; la cobertura alcanzada y el error se miden en prueba. Si "
            "la cobertura alcanzada no coincide con la nominal, manda la alcanzada."
        ),
        display=display,
        raw=raw,
    )


def conformal_table(payload: Mapping) -> Table:
    """Coverage, set size and per-class coverage of the two conformal variants."""
    rows = []
    for model_name, block in _models(payload):
        for variant in CONFORMAL_ORDER:
            sets = block["conformal"][variant]
            rows.append(
                {
                    "modelo": MODEL_LABELS.get(model_name, model_name),
                    "variante": CONFORMAL_LABELS.get(variant, variant),
                    "cobertura": sets["coverage"]["mean"],
                    "tamano_medio": sets["average_set_size"]["mean"],
                    "cobertura_clase_0": sets["coverage_class_0"]["mean"],
                    "cobertura_clase_1": sets["coverage_class_1"]["mean"],
                    "conjuntos_vacios": sets["share_of_empty_sets"]["mean"],
                }
            )
    raw = pd.DataFrame(rows)
    display = raw.copy()
    for column in raw.columns[2:]:
        display[column] = [_format(value) for value in raw[column]]
    display = display.rename(
        columns={
            "modelo": "Modelo",
            "variante": "Variante",
            "cobertura": "Cobertura",
            "tamano_medio": "Tamaño medio",
            "cobertura_clase_0": "Cobertura clase 0",
            "cobertura_clase_1": "Cobertura clase 1",
            "conjuntos_vacios": "Conjuntos vacíos",
        }
    )
    return Table(
        name="conforme",
        title="Predicción conforme: cobertura y tamaño del conjunto",
        note=(
            "Alfa = 0,1. La garantía es marginal (en promedio), no por clase; "
            "por eso se reporta también la cobertura de cada clase. La variante "
            "Mondrian calibra una puntuación por clase."
        ),
        display=display,
        raw=raw,
    )


def _calibration_sizes(n_calibration: int) -> list[int]:
    """Grid of calibration sizes, always ending on the full split."""
    return [size for size in CONFORMAL_SIZE_GRID if size < n_calibration] + [n_calibration]


def _spread_within_and_between_seeds(
    *, stds_within_each_seed: Sequence[float], means_of_each_seed: Sequence[float]
) -> float:
    """Total standard deviation, by the law of total variance."""
    variance_within_seeds = np.mean(np.square(stds_within_each_seed))
    variance_between_seeds = np.var(means_of_each_seed)
    return float(np.sqrt(variance_within_seeds + variance_between_seeds))


def conformal_size_table(
    payload: Mapping,
    calibration_archives: Mapping[str, Sequence[CalibrationArchive]],
    archives: Mapping[str, Sequence[PredictionArchive]],
    *,
    repeats: int = CONFORMAL_SUBSAMPLES_PER_SIZE,
    seed: int = 0,
) -> Table:
    """Coverage of both conformal variants as the calibration set grows."""
    alpha = float(payload["config"]["alpha"])
    rows = []
    for model_name, _ in _models(payload):
        n_calibration = calibration_archives[model_name][0].n_samples()
        sizes = _calibration_sizes(n_calibration)
        for variant in CONFORMAL_ORDER:
            per_size: dict[int, list] = {size: [] for size in sizes}
            for calibration, archive in zip(
                calibration_archives[model_name], archives[model_name], strict=True
            ):
                points = coverage_by_calibration_size(
                    calibration.probabilities,
                    calibration.labels,
                    archive.probabilities["softmax"],
                    archive.labels,
                    sizes=sizes,
                    alpha=alpha,
                    variant=variant,
                    repeats=repeats,
                    seed=seed,
                )
                for point in points:
                    per_size[point.size].append(point)
            for size in sizes:
                points = per_size[size]
                means = [point.coverage for point in points]
                spread = _spread_within_and_between_seeds(
                    stds_within_each_seed=[point.coverage_std for point in points],
                    means_of_each_seed=means,
                )
                rows.append(
                    {
                        "modelo": MODEL_LABELS.get(model_name, model_name),
                        "variante": CONFORMAL_LABELS.get(variant, variant),
                        "tamano": size,
                        "cobertura": float(np.mean(means)),
                        "desviacion": spread,
                        "conjuntos_vacios": float(np.mean([p.empty_sets for p in points])),
                        "tamano_medio": float(np.mean([p.average_set_size for p in points])),
                    }
                )

    raw = pd.DataFrame(rows)
    sizes = sorted(raw["tamano"].unique())
    labels = {size: f"n = {size}" if size != sizes[-1] else f"n = {size} (todo)" for size in sizes}
    display = raw[["modelo", "variante"]].drop_duplicates().reset_index(drop=True)
    for size in sizes:
        subset = raw[raw["tamano"] == size].set_index(["modelo", "variante"])["cobertura"]
        display[labels[size]] = [
            _format(subset.loc[(model, variant)])
            for model, variant in zip(display["modelo"], display["variante"], strict=True)
        ]
    display = display.rename(columns={"modelo": "Modelo", "variante": "Variante"})
    alpha_label = f"{alpha:g}".replace(".", ",")
    return Table(
        name="conforme_tamano",
        title="Cobertura conforme frente al tamaño del conjunto de calibración",
        note=(
            f"Alfa = {alpha_label}. Cada celda promedia {repeats} submuestreos por "
            "semilla y las cinco semillas; la desviación del CSV combina las dos "
            "fuentes. La última columna usa el conjunto de calibración completo: si "
            "la cobertura sigue por debajo del nivel nominal con todos los casos, el "
            "motivo no es el tamaño."
        ),
        display=display,
        raw=raw,
    )


def subgroup_table(
    payload: Mapping,
    model_name: str,
    archives: Sequence[PredictionArchive],
    subgroups: Sequence[Subgroup],
) -> Table:
    """Calibration, error detection and conformal coverage per subgroup.

    The masks slice the stored test predictions; nothing is refitted and every
    cell is the mean of the per-seed values. The AUROC is averaged over the
    seeds where it is defined. Conformal coverage is reported for both variants
    even though their guarantee is marginal, not conditional on the subgroup.
    """
    if not archives:
        raise ValueError(f"{model_name}: at least one seed archive is needed")
    labels = archives[0].labels
    for archive in archives[1:]:
        if not np.array_equal(labels, archive.labels):
            raise ValueError(
                f"{model_name}: the seeds do not share the same test labels; "
                "the subgroup slices would compare different samples"
            )
    if model_name not in payload["aggregate"]["models"]:
        raise ValueError(f"model {model_name!r} is not in the payload")
    block = payload["aggregate"]["models"][model_name]
    methods = _methods(block)

    rows = []
    for subgroup in subgroups:
        mask = np.asarray(subgroup.mask)
        if mask.ndim != 1 or mask.size != labels.size:
            raise ValueError(
                f"subgroup {subgroup.label!r} has mask shape {mask.shape}, "
                f"expected ({labels.size},)"
            )
        if mask.dtype != bool:
            raise ValueError(f"subgroup {subgroup.label!r} mask must be boolean, got {mask.dtype}")
        if not mask.any():
            raise ValueError(f"subgroup {subgroup.label!r} has no test samples")

        group_labels = labels[mask]
        row: dict[str, object] = {
            "atributo": subgroup.attribute,
            "valor": subgroup.value,
            "subgrupo": subgroup.label,
            "n": int(mask.sum()),
            "tasa_positivos": float(group_labels.mean()),
        }
        for method in methods:
            probabilities = [archive.probabilities[method][mask] for archive in archives]
            errors = [float(np.mean(~is_correct(probs, group_labels))) for probs in probabilities]
            eces = [ece(probs, group_labels) for probs in probabilities]
            aurocs = [
                error_auroc(
                    1.0 - probs.max(axis=1),
                    is_correct(probs, group_labels),
                )
                for probs in probabilities
            ]
            defined_aurocs = [value for value in aurocs if value is not None]
            row[f"error_{method}"] = float(np.mean(errors))
            row[f"ece_{method}"] = float(np.mean(eces))
            row[f"auroc_{method}"] = float(np.mean(defined_aurocs)) if defined_aurocs else None
            row[f"n_semillas_auroc_{method}"] = len(defined_aurocs)

        for variant in CONFORMAL_ORDER:
            coverages = []
            sizes = []
            empty_rates = []
            for archive in archives:
                sets = archive.conformal_sets[variant][mask]
                coverages.append(empirical_coverage(sets, group_labels))
                sizes.append(average_set_size(sets))
                empty_rates.append(share_of_empty_sets(sets))
            row[f"cobertura_{variant}"] = float(np.mean(coverages))
            row[f"tamano_{variant}"] = float(np.mean(sizes))
            row[f"vacios_{variant}"] = float(np.mean(empty_rates))
        rows.append(row)

    raw = pd.DataFrame(rows)
    display = pd.DataFrame({"Subgrupo": raw["subgrupo"], "n": raw["n"]})
    if "softmax" in methods:
        display["Error softmax"] = [_format(value) for value in raw["error_softmax"]]
    for method in methods:
        label = METHOD_LABELS.get(method, method)
        display[f"ECE {label}"] = [_format(value) for value in raw[f"ece_{method}"]]
    for method in methods:
        label = METHOD_LABELS.get(method, method)
        display[f"AUROC {label}"] = [_format(value) for value in raw[f"auroc_{method}"]]
    display["Cobertura marginal"] = [_format(value) for value in raw["cobertura_marginal"]]
    display["Cobertura Mondrian"] = [_format(value) for value in raw["cobertura_class_conditional"]]
    return Table(
        name=f"subgrupos_{model_name}",
        title=f"Resultados por subgrupos: {MODEL_LABELS.get(model_name, model_name)}",
        note=(
            "Cada fila resume un subgrupo del conjunto de prueba y cada celda es la "
            "media entre las cinco semillas. El AUROC se promedia sobre las semillas "
            "en que está definido. La cobertura conforme es empírica en prueba y la "
            "garantía no es condicional al subgrupo. El CSV guarda además la "
            "prevalencia, el tamaño medio del conjunto, los conjuntos vacíos y las "
            "métricas de todos los métodos."
        ),
        display=display,
        raw=raw,
    )


def paired_table(payload: Mapping) -> Table:
    """Wilcoxon signed-rank test of the pre-declared comparisons, per metric.

    The test pairs the five seeds. With five pairs the smallest two-sided
    p-value is 0.0625, so the table reports the effect size next to it: the
    p-value only says whether the direction is unanimous, the effect says how
    large and how consistent the difference is.
    """
    rows = []
    for model_name, block in _models(payload):
        for method, reference, label in PAIRED_COMPARISONS:
            if method not in block["methods"] or reference not in block["methods"]:
                continue
            for key, metric_label in PAIRED_METRICS:
                values_a = block["methods"][method]["metrics"][key]["values"]
                values_b = block["methods"][reference]["metrics"][key]["values"]
                test = wilcoxon_paired(values_a, values_b)
                rows.append(
                    {
                        "modelo": MODEL_LABELS.get(model_name, model_name),
                        "comparacion": label,
                        "metrica": metric_label,
                        "diferencia": _mean_difference(values_a, values_b),
                        "p_valor": test.p_value,
                        "efecto": test.effect_size,
                        "n_pares": test.n_pairs,
                    }
                )

    models = [name for name, _ in _models(payload)]
    if len(models) > 1:
        for method in ("softmax", "ensemble"):
            blocks = [
                payload["aggregate"]["models"][name]["methods"].get(method) for name in models
            ]
            if any(block is None for block in blocks):
                continue
            for key, metric_label in PAIRED_METRICS:
                values_a = blocks[0]["metrics"][key]["values"]
                values_b = blocks[1]["metrics"][key]["values"]
                test = wilcoxon_paired(values_a, values_b)
                rows.append(
                    {
                        "modelo": "—",
                        "comparacion": (
                            f"{MODEL_LABELS.get(models[0], models[0])} - "
                            f"{MODEL_LABELS.get(models[1], models[1])} ({method})"
                        ),
                        "metrica": metric_label,
                        "diferencia": _mean_difference(values_a, values_b),
                        "p_valor": test.p_value,
                        "efecto": test.effect_size,
                        "n_pares": test.n_pairs,
                    }
                )

    raw = pd.DataFrame(rows)
    display = raw.copy()
    for column in ("diferencia", "p_valor", "efecto"):
        display[column] = [_format(value) for value in raw[column]]
    display = display.rename(
        columns={
            "modelo": "Modelo",
            "comparacion": "Comparación",
            "metrica": "Métrica",
            "diferencia": "Diferencia media",
            "p_valor": "p",
            "efecto": "Tamaño del efecto",
            "n_pares": "Pares",
        }
    )
    return Table(
        name="pareado",
        title="Contrastes pareados por semilla (Wilcoxon)",
        note=(
            "Diferencia media entre las cinco semillas y prueba de rangos con signo. "
            "El signo positivo indica que el primer método es mayor. Con cinco pares "
            "el p bilateral más pequeño posible es 0,0625: el test no puede alcanzar "
            "0,05 y se reporta el tamaño del efecto, no una significación que no existe."
        ),
        display=display,
        raw=raw,
    )


def decision_table(
    payload: Mapping,
    archives: Mapping[str, Sequence[PredictionArchive]],
) -> Table:
    """Net benefit of deriving a case, by threshold of predicted error risk.

    The event is "the base model errs" and the action is "derive the case". The
    risk score of each method is ``1 - max(p)``: a method that separates the
    errors better earns more net benefit for the same number of referrals. The
    event is fixed to the base model's softmax prediction, so every method of
    that model is scored against the same errors and the references do not
    depend on the method.

    The net benefit is nonlinear in the probabilities, so the five seeds are
    averaged *after* computing it on each seed, not before. Deriving everyone
    and deriving nobody are the references: a rule only earns its place at a
    threshold when it beats both.
    """
    rows = []
    for model_name, block in _models(payload):
        errors_per_seed = [
            (archive.probabilities["softmax"].argmax(axis=1) != archive.labels).astype(int)
            for archive in archives[model_name]
        ]
        for method in _methods(block):
            per_seed = [
                net_benefit(
                    1.0 - archive.probabilities[method].max(axis=1),
                    errors,
                    TABLE_THRESHOLDS,
                )
                for archive, errors in zip(archives[model_name], errors_per_seed, strict=True)
            ]
            mean = np.mean(per_seed, axis=0)
            for threshold, value in zip(TABLE_THRESHOLDS, mean, strict=True):
                rows.append(
                    {
                        "modelo": MODEL_LABELS.get(model_name, model_name),
                        "metodo": METHOD_LABELS.get(method, method),
                        "umbral": threshold,
                        "beneficio_neto": float(value),
                    }
                )

        per_seed_all = [
            treat_all_net_benefit(errors, TABLE_THRESHOLDS) for errors in errors_per_seed
        ]
        for method_label, values in (
            ("Derivar a todos", np.mean(per_seed_all, axis=0)),
            ("Derivar a nadie", np.zeros(len(TABLE_THRESHOLDS))),
        ):
            for threshold, value in zip(TABLE_THRESHOLDS, values, strict=True):
                rows.append(
                    {
                        "modelo": MODEL_LABELS.get(model_name, model_name),
                        "metodo": method_label,
                        "umbral": threshold,
                        "beneficio_neto": float(value),
                    }
                )

    raw = pd.DataFrame(rows)
    wide = raw.pivot_table(
        index=["modelo", "metodo"],
        columns="umbral",
        values="beneficio_neto",
        sort=False,
    )
    display = pd.DataFrame(
        {
            "Modelo": wide.index.get_level_values(0),
            "Método": wide.index.get_level_values(1),
        }
    )
    for threshold in TABLE_THRESHOLDS:
        display[_threshold_label(threshold)] = [_format(value) for value in wide[threshold]]
    return Table(
        name="decision",
        title="Beneficio neto de derivar según el riesgo de error",
        note=(
            "El evento es que el modelo base se equivoque y la acción es derivar "
            "el caso. El riesgo es 1 - max(p), la incertidumbre del método. "
            "Beneficio neto = errores derivados por caso menos derivaciones "
            "innecesarias ponderadas por pt / (1 - pt), donde pt es el riesgo de "
            "error a partir del cual se deriva. Media entre semillas, calculada "
            "semilla a semilla. «Derivar a todos» y «derivar a nadie» son las dos "
            "referencias: en un umbral dado, un método solo aporta si supera a "
            "las dos."
        ),
        display=display,
        raw=raw,
    )


def _threshold_label(threshold: float) -> str:
    """Column label of a threshold, with a comma decimal."""
    return f"{threshold:.2f}".replace(".", ",")


def cost_table(payload: Mapping, cost: Mapping) -> Table:
    """Price of every method next to the quality it buys.

    The multipliers come from the protocol (one training, or one per member);
    the latency comes from ``results/cost``, measured on one machine with one
    batch size. Both are shown together because a method that improves the ECE
    at five times the cost is a different recommendation from one that improves
    it at the same cost.
    """
    ensemble_size = int(payload["config"]["ensemble_size"])
    mc_dropout_passes = int(payload["config"]["mc_dropout_passes"])

    rows = []
    for model_name, block in _models(payload):
        measured = cost.get("models", {}).get(model_name, {})
        timings = measured.get("methods", {})
        parameters = measured.get("parameters")
        for method in _methods(block):
            metrics = block["methods"][method]["metrics"]
            structural = method_cost(
                method,
                ensemble_size=ensemble_size,
                mc_dropout_passes=mc_dropout_passes,
            )
            rows.append(
                {
                    "modelo": MODEL_LABELS.get(model_name, model_name),
                    "metodo": METHOD_LABELS.get(method, method),
                    "entrenamientos": structural.trainings,
                    "pasadas": structural.forward_passes,
                    "latencia_us": timings.get(method, {}).get("microseconds_per_case"),
                    "parametros": parameters,
                    "ece": _summary_mean(metrics.get("ece")),
                    "error_auroc": _summary_mean(metrics.get("error_auroc")),
                    "aurc": _summary_mean(metrics.get("aurc")),
                }
            )

    raw = pd.DataFrame(rows)
    display = pd.DataFrame(
        {
            "Modelo y método": [
                f"{modelo} · {metodo}"
                for modelo, metodo in zip(raw["modelo"], raw["metodo"], strict=True)
            ],
            "Entrenamientos": [f"{value}" for value in raw["entrenamientos"]],
            "Pasadas": [f"{value}" for value in raw["pasadas"]],
            "Latencia (µs/caso)": [_format(value, decimals=1) for value in raw["latencia_us"]],
            "ECE": [_format(value) for value in raw["ece"]],
            "AUROC de errores": [_format(value) for value in raw["error_auroc"]],
            "AURC": [_format(value) for value in raw["aurc"]],
        }
    )
    return Table(
        name="coste",
        title="Precio de cada método junto a su calidad (media entre semillas)",
        note=_cost_note(cost, ensemble_size=ensemble_size),
        display=display,
        raw=raw,
    )


def _summary_mean(summary: Mapping | None) -> float | None:
    """Mean of an aggregated metric, or ``None`` when the metric is undefined."""
    if summary is None:
        return None
    return summary.get("mean")


def _cost_note(cost: Mapping, *, ensemble_size: int) -> str:
    """Protocol of the latency measurement, written into the table."""
    device = cost.get("device_name") or cost.get("device", "—")
    return (
        f"Latencia medida en {device}, con lotes de {cost.get('batch_size', '—')} casos y "
        f"la mediana de {cost.get('batches', '—')} lotes, sobre modelos de la misma "
        "arquitectura sin entrenar: el tiempo de una pasada depende de las formas y del "
        f"lote, no de los pesos. El ensemble guarda {ensemble_size} copias del modelo. La "
        "predicción conforme no aparece porque cuesta una pasada, igual que softmax; su "
        "calidad se mide en la tabla de cobertura."
    )


def _mean_difference(values_a: Sequence[float | None], values_b: Sequence[float | None]) -> float:
    """Mean of ``a - b`` over the pairs where both values are defined."""
    differences = [
        float(a) - float(b)
        for a, b in zip(values_a, values_b, strict=True)
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
    ]
    if not differences:
        raise ValueError("no pair has both values defined")
    return float(np.mean(differences))


def write_table(table: Table, stem: Path) -> None:
    """Write the Markdown and CSV versions of ``table`` next to ``stem``."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text(
        to_markdown(table.display, title=table.title, note=table.note),
        encoding="utf-8",
    )
    table.raw.to_csv(stem.with_suffix(".csv"), index=False, float_format="%.10g")


def to_markdown(frame: pd.DataFrame, *, title: str, note: str | None = None) -> str:
    """Render a table as GitHub-flavoured Markdown, without extra dependencies."""
    lines = [f"# {title}", ""]
    if note:
        lines.extend([note, ""])
    lines.append("| " + " | ".join(str(column) for column in frame.columns) + " |")
    lines.append("| " + " | ".join("---" for _ in frame.columns) + " |")
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines) + "\n"


def _models(payload: Mapping):
    items = list(payload["aggregate"]["models"].items())
    return sorted(
        items,
        key=lambda item: MODEL_ORDER.index(item[0]) if item[0] in MODEL_ORDER else len(MODEL_ORDER),
    )


def _methods(block: Mapping) -> list[str]:
    present = set(block["methods"])
    ordered = [method for method in METHOD_ORDER if method in present]
    return ordered + sorted(present - set(ordered))


def _coverages(selective: Mapping) -> list[float]:
    coverages = []
    for key in selective:
        if key.startswith("coverage_at_threshold_"):
            coverages.append(float(key.removeprefix("coverage_at_threshold_")))
    return sorted(coverages, reverse=True)


def _bootstrap_values(
    probabilities: Sequence[np.ndarray],
    labels: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap the metrics, averaging over seeds inside each resample."""

    def statistic(index: np.ndarray) -> np.ndarray:
        sampled_labels = labels[index]
        per_metric: dict[str, list[float]] = {key: [] for key, _ in BOOTSTRAP_METRICS}

        for probs in probabilities:
            sampled_probs = probs[index]
            metrics = metrics_from_probabilities(
                sampled_probs,
                sampled_labels,
                uncertainty=1.0 - sampled_probs.max(axis=1),
            )
            for key, _ in BOOTSTRAP_METRICS:
                if metrics[key] is not None:
                    per_metric[key].append(metrics[key])

        return np.asarray(
            [
                float(np.mean(per_metric[key])) if per_metric[key] else np.nan
                for key, _ in BOOTSTRAP_METRICS
            ],
            dtype=float,
        )

    return bootstrap_values(statistic, labels.size, n_resamples=n_resamples, seed=seed)


def _pivot(
    raw: pd.DataFrame,
    *,
    index: tuple[str, ...],
    columns: str,
    values: tuple[str, ...],
    order: Sequence[str],
) -> pd.DataFrame:
    """Wide table with ``mean ± std`` in each metric column."""
    rows = []
    for key, group in raw.groupby(list(index), sort=False):
        key_values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(index, key_values, strict=True))
        for metric in order:
            subset = group[group[columns] == metric]
            if subset.empty:
                row[metric] = "—"
            else:
                row[metric] = _format_pair(subset.iloc[0][values[0]], subset.iloc[0][values[1]])
        rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap_display(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "modelo": raw["modelo"],
            "metodo": raw["metodo"],
            "metrica": raw["metrica"],
            "media": [_format(value) for value in raw["media_semillas"]],
            "intervalo": [
                f"[{_format(low)}; {_format(high)}]"
                for low, high in zip(raw["ic_bajo"], raw["ic_alto"], strict=True)
            ],
        }
    ).rename(
        columns={
            "modelo": "Modelo",
            "metodo": "Método",
            "metrica": "Métrica",
            "media": "Media",
            "intervalo": "Intervalo",
        }
    )


def _selective_display(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model_name, method), block in raw.groupby(["modelo", "metodo"], sort=False):
        row = {"modelo": model_name, "metodo": method}
        for record in block.itertuples(index=False):
            label = f"{record.cobertura_nominal * 100:.0f} %"
            row[f"Umbral {label}"] = _format(record.umbral)
            row[f"Cobertura {label}"] = _format(record.cobertura_alcanzada)
            row[f"Error {label}"] = _format(record.error)
        rows.append(row)
    return pd.DataFrame(rows).rename(columns={"modelo": "Modelo", "metodo": "Método"})


def _format_pair(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "—"
    if std is None:
        return _format(mean)
    return f"{_format(mean)} ± {_format(std)}"


def _format(value: float | None, decimals: int = 4) -> str:
    """Four decimals with a comma, or an em dash when the value is undefined."""
    if value is None:
        return "—"
    number = float(value)
    if not np.isfinite(number):
        return "—"
    return f"{number:.{decimals}f}".replace(".", ",")
