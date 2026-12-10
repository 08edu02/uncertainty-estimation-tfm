"""Run every step of the pipeline in order.

Usage
-----
``uv run python scripts/run_all.py``
``uv run python scripts/run_all.py --dry-run``
``uv run python scripts/run_all.py --skip-download --skip-eda``
``uv run python scripts/run_all.py --scenarios credit --skip-cost``

The script only parses arguments and reports failures; the chain lives in
:mod:`uq.pipeline`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:  # allow running without installation
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uq.pipeline import SCENARIOS, build_steps, run_steps  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the commands without running them",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="keep the datasets already under data/",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="keep the exploratory analysis already under results/eda",
    )
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="keep the runs already under results/runs and results/raw",
    )
    parser.add_argument(
        "--skip-cost",
        action="store_true",
        help="keep the latency measurements already under results/cost",
    )
    parser.add_argument(
        "--skip-tables",
        action="store_true",
        help="keep results/tables as they are",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="keep the figures already under results/figures",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIOS),
        choices=list(SCENARIOS),
        help="scenarios to run and tabulate (default: both)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    steps = build_steps(
        download=not args.skip_download,
        eda=not args.skip_eda,
        experiments=not args.skip_experiments,
        cost=not args.skip_cost,
        tables=not args.skip_tables,
        figures=not args.skip_figures,
        scenarios=args.scenarios,
    )

    try:
        run_steps(steps, dry_run=args.dry_run, cwd=PROJECT_ROOT)
    except subprocess.CalledProcessError as error:
        failed = " ".join(str(part) for part in error.cmd)
        print(f"[run_all] stopped at: {failed}", file=sys.stderr)
        return error.returncode or 1

    if not args.dry_run:
        print("[run_all] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
