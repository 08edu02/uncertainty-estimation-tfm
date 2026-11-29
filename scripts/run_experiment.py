"""Run one scenario end to end and write its result files.

Usage
-----
``uv run python scripts/run_experiment.py configs/credit.yaml``

The script only parses arguments; every step lives in :mod:`uq.experiment`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uq.experiment import ExperimentConfig, run_experiment, summarise_table
from uq.settings import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        type=Path,
        help="YAML file with the experiment configuration (for example configs/credit.yaml)",
    )
    parser.add_argument(
        "--print-table",
        action="store_true",
        help="print the aggregated metrics of the run as a table",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = ExperimentConfig.from_yaml(config_path)

    payload = run_experiment(config)

    print(json.dumps(payload["data"], indent=2))
    if args.print_table:
        table = summarise_table(payload)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
