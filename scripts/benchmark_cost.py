"""Measure the inference cost of every method and write it under results/cost.

Usage
-----
``uv run python scripts/benchmark_cost.py``
``uv run python scripts/benchmark_cost.py --scenarios credit --batches 50``

The models are built, not trained: a forward pass costs the same with any
weights. Run it on the machine that will report the latency and keep the batch
size and the number of batches in the result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uq.benchmark import BenchmarkConfig, benchmark_scenario
from uq.report import load_summary
from uq.settings import ensure_dir, results_dir

DEFAULT_SCENARIOS = ("credit", "pneumonia")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_SCENARIOS),
        choices=list(DEFAULT_SCENARIOS),
        help="scenarios to measure (default: both)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="samples per forward pass (default: 256)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=100,
        help="measured batches per method (default: 100)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="discarded batches before measuring (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="directory for the measurements (default: results/cost)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = ensure_dir(args.output if args.output is not None else results_dir() / "cost")
    config = BenchmarkConfig(
        batch_size=args.batch_size,
        batches=args.batches,
        warmup=args.warmup,
    )

    for scenario in args.scenarios:
        payload = load_summary(scenario)
        measured = benchmark_scenario(
            scenario=scenario,
            models=payload["data"]["models"],
            input_dim=payload["data"]["input_dim"],
            ensemble_size=payload["config"]["ensemble_size"],
            mc_dropout_passes=payload["config"]["mc_dropout_passes"],
            config=config,
        )
        path = output / f"{scenario}.json"
        path.write_text(
            json.dumps(measured, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"[{scenario}] {path}")
        for model_name, block in measured["models"].items():
            for method, timing in block["methods"].items():
                per_case = timing["microseconds_per_case"]
                print(f"[{scenario}] {model_name:8s} {method:12s} {per_case:.2f} us/case")


if __name__ == "__main__":
    main()
