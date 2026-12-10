"""Tests for the chain that regenerates every result."""

from __future__ import annotations

import subprocess

import pytest

from uq.pipeline import Step, build_steps, run_steps


class RecordingRunner:
    """Runner that records the commands and fails on request."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.commands: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, command, *, check, cwd=None):
        self.commands.append(list(command))
        if self.fail_on is not None and self.fail_on in command:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)


def test_the_chain_goes_from_the_data_to_the_figures() -> None:
    steps = build_steps("python", scenarios=("credit",))
    assert [step.name for step in steps] == [
        "data",
        "eda",
        "experiment (credit)",
        "cost",
        "tables",
        "figures",
    ]


def test_each_experiment_receives_its_own_config() -> None:
    steps = build_steps("python")
    configs = [step.command[2] for step in steps if step.name.startswith("experiment")]
    assert configs == ["configs/credit.yaml", "configs/pneumonia.yaml"]


def test_skipping_a_step_removes_only_that_step() -> None:
    steps = build_steps("python", download=False, cost=False)
    assert [step.name for step in steps] == [
        "eda",
        "experiment (credit)",
        "experiment (pneumonia)",
        "tables",
        "figures",
    ]


def test_the_figures_survive_skipping_the_tables() -> None:
    steps = build_steps("python", tables=False)
    names = [step.name for step in steps]
    assert "tables" not in names
    assert names[-1] == "figures"


def test_a_single_scenario_can_be_selected() -> None:
    steps = build_steps("python", scenarios=("pneumonia",))
    names = [step.name for step in steps]
    assert "experiment (pneumonia)" in names
    assert "experiment (credit)" not in names


def test_the_chain_stops_at_the_first_failure() -> None:
    runner = RecordingRunner(fail_on="configs/credit.yaml")
    with pytest.raises(subprocess.CalledProcessError):
        run_steps(build_steps("python"), runner=runner, log=lambda _: None)
    assert runner.commands[-1][2] == "configs/credit.yaml"
    assert len(runner.commands) == 3


def test_the_dry_run_prints_without_running() -> None:
    runner = RecordingRunner()
    lines: list[str] = []
    run_steps(
        build_steps("python", scenarios=("credit",)),
        dry_run=True,
        runner=runner,
        log=lines.append,
    )
    assert runner.commands == []
    assert len(lines) == 6
    assert lines[0].endswith("scripts/download_data.py")
    assert lines[-1].endswith("scripts/make_figures.py")


def test_every_step_is_logged_with_its_index_and_duration() -> None:
    lines: list[str] = []
    steps = [Step("one", ("python", "a.py")), Step("two", ("python", "b.py"))]
    run_steps(steps, runner=RecordingRunner(), log=lines.append)
    assert lines[0] == "[1/2] one: python a.py"
    assert lines[1].startswith("[1/2] one: ")
    assert lines[1].endswith(" s")
    assert lines[2] == "[2/2] two: python b.py"
    assert lines[3].startswith("[2/2] two: ")
