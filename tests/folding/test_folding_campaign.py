"""Unit scheduling across independent GPU tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from riboloop_bench.folding import campaign, cli
from riboloop_bench.folding.campaign import all_units, assigned_units


def test_campaign_assigns_every_unit_once() -> None:
    tasks = assigned_units(24)
    scheduled = [unit for task in tasks for unit in task]
    assert sorted(scheduled, key=str) == sorted(all_units(), key=str)
    assert len(scheduled) == 32
    assert all(len(task) == 1 for task in tasks if task[0][1] == "bprna")


def test_loop_counts_keep_operating_points_separate() -> None:
    models = ("Riboloop-100M-Base", "Riboloop-100M-Base-K12")
    tasks = assigned_units(16, models)
    scheduled = [unit for task in tasks for unit in task]
    assert sorted(scheduled, key=str) == sorted(all_units(models), key=str)
    assert len(set(scheduled)) == 32
    assert {unit[0] for unit in scheduled} == set(models)
    assert all(sum(unit[0] == model for unit in scheduled) == 16 for model in models)


def test_assignment_is_deterministic() -> None:
    first = assigned_units(15, ["GB.RNA-650M", "RIBOSPAN-1K-15"])
    assert first == assigned_units(15, ["GB.RNA-650M", "RIBOSPAN-1K-15"])
    assert first[0] == [("GB.RNA-650M", "bprna", None)]


def test_task_runs_its_units_with_config_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[Any, ...]] = []

    def fake_run_unit(*args: Any, **kwargs: Any) -> Path:
        calls.append((*args, kwargs))
        return tmp_path

    monkeypatch.setattr(campaign, "run_unit", fake_run_unit)
    assert cli.main(["campaign", "--task-index", "0", "--num-tasks", "24", "--run-dir", str(tmp_path)]) == 0
    assert len(calls) == 1
    model, unit, fold, root, kwargs = calls[0]
    assert (model, unit, fold, root) == ("Riboloop-10M-Base", "bprna", None, tmp_path)
    assert kwargs["require_gpu"] is True
    assert (kwargs["batch_size"], kwargs["epochs"], kwargs["learning_rate"], kwargs["seed"]) == (4, 15, 1e-4, 42)


def test_dry_run_only_prints(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(campaign, "run_unit", lambda *a, **k: pytest.fail("dry run must not train"))
    cli.main(["campaign", "--task-index", "1", "--num-tasks", "24", "--run-dir", "out", "--dry-run"])
    assert capsys.readouterr().out.strip() == "model=Riboloop-100M-Base unit=bprna fold=None"
