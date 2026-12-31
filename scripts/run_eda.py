"""Run the minimum exploratory analysis required before modelling.

It reads the datasets downloaded by ``scripts/download_data.py``, writes one
JSON summary per scenario, a Markdown report and the EDA figures. Everything
here is regenerable with a single command, which is what the thesis requires.

Examples
--------
    uv run python scripts/run_eda.py
    uv run python scripts/run_eda.py --size 64
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

from uq.data import credit, pneumonia, splits
from uq.eda import figures, summary
from uq.settings import data_dir, ensure_dir, figures_dir, results_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--results-dir", type=Path, default=results_dir())
    parser.add_argument("--figures-dir", type=Path, default=figures_dir())
    parser.add_argument(
        "--size",
        type=int,
        default=pneumonia.DEFAULT_SIZE,
        choices=pneumonia.SUPPORTED_SIZES,
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="partition seed, the split_seed of configs/pneumonia.yaml (default: %(default)s)",
    )
    return parser.parse_args(argv)


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return path


def _credit_report(payload: dict[str, Any]) -> list[str]:
    target = payload["target"]
    lines = [
        "### Escenario tabular (crédito)",
        "",
        f"- Filas: {payload['n_rows']:,} · variables: {payload['n_features']}",
        f"- Duplicados exactos (sin la etiqueta): {payload['n_duplicate_rows']:,}",
        f"- Valores faltantes: {payload['n_missing_values']:,}",
        f"- Tasa de impago: {target['positive_rate']:.4f} "
        f"({target['counts'].get('1', 0):,} de {payload['n_rows']:,})",
        "",
        "| Grupo | n | Tasa de impago |",
        "| --- | ---: | ---: |",
    ]
    for column, groups in payload["groups"].items():
        for group, stats in groups.items():
            lines.append(f"| {column} = {group} | {stats['n']:,} | {stats['positive_rate']:.4f} |")
    lines.append("")
    return lines


def _pneumonia_report(payload: dict[str, Any]) -> list[str]:
    lines = [
        "### Escenario de imágenes (PneumoniaMNIST)",
        "",
        "| Conjunto | Imágenes | Clase 0 | Clase 1 | Proporción clase 1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split, stats in payload.items():
        lines.append(
            f"| {split} | {stats['n_samples']:,} | {stats['class_counts'].get('0', 0):,} "
            f"| {stats['class_counts'].get('1', 0):,} | {stats['class_rates'].get('1', 0):.4f} |"
        )
    first = next(iter(payload.values()))
    lines += [
        "",
        f"- Forma de las imágenes: {first['shape']} ({first['dtype']}), "
        f"píxeles en [{first['pixel_min']:.0f}, {first['pixel_max']:.0f}]",
        f"- Media de píxel: {first['pixel_mean']:.2f} ± {first['pixel_std']:.2f}",
        "",
    ]
    return lines


def _duplicates_report(payload: dict[str, Any]) -> list[str]:
    within = payload["extra_copies_within_set"]
    shared = payload["groups_shared"]
    lines = [
        "#### Imágenes idénticas",
        "",
        f"- Grupos de imágenes idénticas píxel a píxel: {payload['n_groups']} "
        f"({payload['extra_copies']} copias sobrantes en {payload['n_images']:,} imágenes)",
        f"- Grupos con dos etiquetas distintas: {payload['groups_with_conflicting_labels']}",
        f"- Grupos repartidos entre particiones: {payload['groups_across_sets']}",
        "",
        "| Partición | Copias sobrantes dentro |",
        "| --- | ---: |",
        *(f"| {name} | {count} |" for name, count in within.items()),
        "",
        "| Par de particiones | Imágenes en común |",
        "| --- | ---: |",
    ]
    for first, second in combinations(within, 2):
        lines.append(f"| {first} y {second} | {shared.get(f'{first}|{second}', 0)} |")
    lines.append("")
    return lines


def _analyse_credit(args: argparse.Namespace, report_dir: Path, plots_dir: Path) -> dict[str, Any]:
    """Write the credit summary and its figures, and return the summary."""
    frame = credit.load(args.data_dir)
    credit_summary = summary.tabular_summary(
        frame,
        credit.TARGET,
        sensitive=credit.SENSITIVE_COLUMNS[:3],
        categorical=credit.CATEGORICAL_COLUMNS,
    )
    _write_json(report_dir / "credit.json", credit_summary)
    figures.plot_credit_class_balance(frame, credit.TARGET, plots_dir / "credit_class_balance.png")
    figures.plot_credit_distributions(frame, plots_dir / "credit_distributions.png")
    print(
        f"[credit] {credit_summary['n_rows']:,} rows, "
        f"positive rate {credit_summary['target']['positive_rate']:.4f}, "
        f"{credit_summary['n_duplicate_rows']} duplicates"
    )
    return credit_summary


def _analyse_pneumonia(
    args: argparse.Namespace, report_dir: Path, plots_dir: Path
) -> dict[str, Any]:
    """Write the summary of each official split and its figures, and return the summary."""
    pneumonia_summary: dict[str, Any] = {}
    class_counts: dict[str, dict[str, int]] = {}
    official_splits = {
        split: pneumonia.load_split(split, args.data_dir, size=args.size)
        for split in pneumonia.SPLITS
    }
    for split, (images, labels) in official_splits.items():
        pneumonia_summary[split] = summary.image_summary(images, labels, split=split)
        class_counts[split] = {
            str(key): int(value) for key, value in pneumonia_summary[split]["class_counts"].items()
        }
        print(f"[pneumonia] {split}: {len(labels):,} images")
    _write_json(report_dir / "pneumonia.json", pneumonia_summary)

    figures.plot_split_balance(
        class_counts,
        plots_dir / "pneumonia_split_balance.png",
        title="PneumoniaMNIST class balance per split",
        class_names=pneumonia.CLASS_NAMES,
    )
    train_images, train_labels = official_splits["train"]
    figures.plot_image_samples(
        train_images,
        train_labels,
        plots_dir / "pneumonia_samples.png",
        class_names=pneumonia.CLASS_NAMES,
    )
    return pneumonia_summary


def _analyse_duplicate_images(args: argparse.Namespace, report_dir: Path) -> dict[str, Any]:
    """Write the summary of identical images across the partition, and return it."""
    pooled_images, pooled_labels, _ = pneumonia.load_pooled(args.data_dir, size=args.size)
    partition = splits.make_image_split(seed=args.split_seed, root=args.data_dir, size=args.size)
    duplicates = summary.duplicate_image_summary(
        pooled_images,
        pooled_labels,
        {name: getattr(partition, name) for name in splits.SPLIT_NAMES},
    )
    _write_json(report_dir / "pneumonia_duplicates.json", duplicates)
    print(
        f"[pneumonia] {duplicates['n_groups']} groups of identical images, "
        f"{duplicates['groups_across_sets']} shared between sets"
    )
    return duplicates


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report_dir = ensure_dir(args.results_dir / "eda")
    plots_dir = ensure_dir(args.figures_dir)

    credit_summary = _analyse_credit(args, report_dir, plots_dir)
    pneumonia_summary = _analyse_pneumonia(args, report_dir, plots_dir)
    duplicates = _analyse_duplicate_images(args, report_dir)

    lines = [
        "# EDA mínimo",
        "",
        "Generado por `scripts/run_eda.py`; no editar a mano.",
        "",
        *_credit_report(credit_summary),
        *_pneumonia_report(pneumonia_summary),
        *_duplicates_report(duplicates),
        "## Figuras",
        "",
        "- `credit_class_balance.png`",
        "- `credit_distributions.png`",
        "- `pneumonia_split_balance.png`",
        "- `pneumonia_samples.png`",
        "",
    ]
    (report_dir / "report.md").write_text("\n".join(lines), "utf-8")
    print(f"[done] report written to {report_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
