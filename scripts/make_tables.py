"""Generate the tables of the thesis from the stored runs.

Usage
-----
``uv run python scripts/make_tables.py``
``uv run python scripts/make_tables.py --scenarios credit --resamples 200``

The per-case predictions must exist under ``results/raw/predictions``; they are
written by ``scripts/run_experiment.py`` (or by ``scripts/run_all.py``). The
credit subgroup table also reads the cleaned credit data to recover sex,
education and age, and checks that the partition labels match the stored
predictions before slicing them. The script only parses arguments; the tables
are built in :mod:`uq.report`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from uq.data import credit
from uq.data.splits import make_credit_split
from uq.report import (
    build_scenario_tables,
    load_archives,
    load_calibration_archives,
    load_cost,
    load_summary,
    write_table,
)
from uq.settings import ensure_dir, results_dir
from uq.subgroups import Subgroup, class_subgroups, credit_subgroups

DEFAULT_SCENARIOS = ("credit", "pneumonia")

PNEUMONIA_CLASS_LABELS: dict[int, str] = {0: "normal (0)", 1: "neumonía (1)"}


def scenario_subgroups(
    scenario: str,
    payload: dict,
    archives: dict,
) -> tuple[Subgroup, ...]:
    """Subgroup masks aligned with the order of the stored test predictions."""
    split_seed = int(payload["config"]["split_seed"])
    if scenario == "credit":
        frame = credit.load()
        partition = make_credit_split(frame, seed=split_seed)
        expected_labels = frame[credit.TARGET].to_numpy(dtype=np.int64)[partition.test]
        subgroups = credit_subgroups(frame, partition.test)
    else:
        expected_labels = next(iter(archives.values()))[0].labels
        subgroups = class_subgroups(expected_labels, value_labels=PNEUMONIA_CLASS_LABELS)

    for model_name, model_archives in archives.items():
        if len(model_archives) != len(payload["seeds"]):
            raise ValueError(
                f"{scenario}: {model_name} has {len(model_archives)} archives "
                f"for {len(payload['seeds'])} seeds"
            )
        for seed, archive in zip(payload["seeds"], model_archives, strict=True):
            if not np.array_equal(archive.labels, expected_labels):
                raise ValueError(
                    f"{scenario}: seed {seed} of {model_name} is not aligned with "
                    "the test rows of the partition"
                )
    return subgroups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_SCENARIOS),
        choices=list(DEFAULT_SCENARIOS),
        help="scenarios to tabulate (default: both)",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=1000,
        help="bootstrap resamples of the confidence intervals (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of the bootstrap resampling (default: 0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="directory for the tables (default: results/tables)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = ensure_dir(args.output if args.output is not None else results_dir() / "tables")

    for scenario in args.scenarios:
        payload = load_summary(scenario)
        archives = load_archives(scenario, payload)
        calibration = None
        try:
            calibration = load_calibration_archives(scenario, payload)
        except FileNotFoundError:
            print(
                f"[{scenario}] no calibration probabilities; run scripts/run_experiment.py "
                "to add the conformal size table"
            )
        cost = load_cost(scenario)
        if cost is None:
            print(
                f"[{scenario}] no cost measurements; run scripts/benchmark_cost.py "
                "to add the cost table"
            )
        tables = build_scenario_tables(
            payload,
            archives,
            cost=cost,
            calibration_archives=calibration,
            subgroups=scenario_subgroups(scenario, payload, archives),
            n_resamples=args.resamples,
            seed=args.seed,
        )
        for table in tables:
            stem = output / f"{scenario}_{table.name}"
            write_table(table, stem)
            print(f"escrito: {stem.with_suffix('.md')} y {stem.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
