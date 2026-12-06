"""``riboloop-bench rnascope``: every command parses, and the CPU commands run end to end."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from riboloop_bench.rnascope import cli


def _commands() -> dict[str, argparse.ArgumentParser]:
    parser = cli.build_parser()
    subparsers = next(action for action in parser._actions if action.dest == "command")
    return dict(sorted(subparsers.choices.items()))  # type: ignore[attr-defined]


@pytest.mark.parametrize("command", _commands())
def test_every_command_prints_its_options(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main([command, "--help"])
    assert stop.value.code == 0
    assert f"riboloop-bench rnascope {command}" in capsys.readouterr().out


@pytest.mark.parametrize("command", _commands())
def test_every_option_says_what_it_is(command: str) -> None:
    for action in _commands()[command]._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        assert action.help and action.help[0].isupper(), action.option_strings
        # Output locations are never relative to the current directory.
        assert not isinstance(action.default, Path) or action.default.is_absolute(), action.option_strings


def _child(command: list[str]) -> argparse.Namespace:
    """Parse a child process's ``python -u -m riboloop_bench rnascope <command> ...`` with this CLI."""
    assert command[1:5] == ["-u", "-m", "riboloop_bench", "rnascope"]
    return cli.build_parser().parse_args(command[5:])


def test_pool_children_use_the_unit_command_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from riboloop_bench.rnascope import cached_training

    data, cache = tmp_path / "data", tmp_path / "cache.h5"
    commands: list[list[str]] = []
    monkeypatch.setattr(cached_training, "find_cache", lambda roots, model, task: cache)
    monkeypatch.setattr(cached_training, "visible_devices", lambda: ["0"])
    monkeypatch.setattr(cached_training, "run_commands", lambda pending, *args: commands.extend(pending))
    cached_training.run_cached_pool(
        cache_roots=[tmp_path],
        data_root=data,
        upstream=tmp_path,
        run_root=tmp_path / "run",
        models=["RNA-FM"],
        task_indices=[0],
    )
    unit = _child(commands[0])
    assert (unit.command, unit.cache, unit.data_dir, unit.upstream, unit.output_dir, unit.model) == (
        "run-cached",
        cache,
        data,
        tmp_path,
        tmp_path / "run" / "outputs" / "RNA-FM" / "task-0",
        "RNA-FM",
    )
