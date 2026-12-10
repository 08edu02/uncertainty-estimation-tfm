"""Generate the figures of the thesis from the stored results.

Usage
-----
``uv run python scripts/make_figures.py``
``uv run python scripts/make_figures.py --output results/figures``

The predictions, the tables and the split files must exist: they are written by
``scripts/run_experiment.py``, ``scripts/make_tables.py`` and
``scripts/download_data.py``. The script only parses arguments; the figures are
built in :mod:`uq.figures`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from uq.figures import build_figures
from uq.settings import figures_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=figures_dir(),
        help="folder for the PNG files (default: results/figures)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in build_figures(args.output):
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
