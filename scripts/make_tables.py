"""Generate the tables of the thesis from the stored runs.

Usage
-----
``uv run python scripts/make_tables.py``
``uv run python scripts/make_tables.py --scenarios credit --resamples 200``

The per-case predictions must exist under ``results/raw/predictions``; they are
written by ``scripts/run_experiment.py`` (or by ``scripts/run_all.py``). The
script only parses arguments; the tables are built in :mod:`uq.report`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from uq.report import (
    build_scenario_tables,
    load_archives,
    load_calibration_archives,
    load_cost,
    load_summary,
    write_table,
)
from uq.settings import ensure_dir, results_dir

DEFAULT_SCENARIOS = ("credit", "pneumonia")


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
            n_resamples=args.resamples,
            seed=args.seed,
        )
        for table in tables:
            stem = output / f"{scenario}_{table.name}"
            write_table(table, stem)
            print(f"escrito: {stem.with_suffix('.md')} y {stem.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
