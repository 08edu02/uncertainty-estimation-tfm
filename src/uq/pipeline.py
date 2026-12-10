"""Chain every step of the public pipeline with one command.

The results of the thesis come from the scripts under ``scripts/``. This module
builds the ordered list of those commands, so the caller can print it, skip the
expensive steps or run the whole chain on another machine. Each step is the same
command a person would type, executed in its own process: a failure stops the
chain with the exit code of the script that failed, and no state is shared
between steps beyond the files they write.

The chain does not include the memory of the thesis. That document is built from
these results outside this repository, so ``results/`` is the contract between
the two.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

SCENARIOS: tuple[str, ...] = ("credit", "pneumonia")


@dataclass(frozen=True)
class Step:
    """One script of the chain with the arguments it receives."""

    name: str
    command: tuple[str, ...]

    def __str__(self) -> str:
        return " ".join(self.command)


def build_steps(
    python: str = sys.executable,
    *,
    download: bool = True,
    eda: bool = True,
    experiments: bool = True,
    cost: bool = True,
    tables: bool = True,
    figures: bool = True,
    scenarios: Sequence[str] = SCENARIOS,
) -> list[Step]:
    """Return the ordered steps of a full regeneration.

    The order is fixed: the data come first, then the exploratory analysis, then
    one experiment per scenario, then the cost measurement, which reads the
    configuration of the runs, then the tables, which read everything, and
    finally the figures, which read the tables and the per-case predictions.

    Each step can be skipped on its own. Skipping the tables keeps the ones
    already on disk and still rebuilds the figures from them.
    """
    steps: list[Step] = []
    if download:
        steps.append(Step("data", (python, "scripts/download_data.py")))
    if eda:
        steps.append(Step("eda", (python, "scripts/run_eda.py")))
    if experiments:
        for scenario in scenarios:
            steps.append(
                Step(
                    f"experiment ({scenario})",
                    (python, "scripts/run_experiment.py", f"configs/{scenario}.yaml"),
                )
            )
    if cost:
        steps.append(Step("cost", (python, "scripts/benchmark_cost.py")))
    if tables:
        steps.append(Step("tables", (python, "scripts/make_tables.py")))
    if figures:
        steps.append(Step("figures", (python, "scripts/make_figures.py")))
    return steps


def run_steps(
    steps: Sequence[Step],
    *,
    dry_run: bool = False,
    cwd: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    log: Callable[[str], None] = print,
) -> int:
    """Run the steps in order and stop at the first failure.

    ``dry_run`` prints the commands instead of running them, which is the way to
    check the chain without touching the results. A failed step raises
    ``subprocess.CalledProcessError`` from the runner, so the caller can report
    the command that stopped the chain.
    """
    for index, step in enumerate(steps, start=1):
        prefix = f"[{index}/{len(steps)}]"
        if dry_run:
            log(f"{prefix} {step}")
            continue
        log(f"{prefix} {step.name}: {step}")
        started = time.perf_counter()
        runner(list(step.command), check=True, cwd=cwd)
        log(f"{prefix} {step.name}: {time.perf_counter() - started:.1f} s")
    return 0
