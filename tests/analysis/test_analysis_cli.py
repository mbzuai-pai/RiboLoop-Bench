"""The ``riboloop-bench analysis`` commands: help without a GPU stack, and argument checks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from riboloop_bench.analysis import cli

ROOT = Path(__file__).resolve().parents[2]
COMMANDS = sorted(next(action for action in cli.build_parser()._actions if action.dest == "command").choices or ())


@pytest.mark.smoke
@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_prints_its_help_without_importing_torch(command: str) -> None:
    probe = (
        "import sys\nfrom riboloop_bench.analysis import cli\n"
        f"try:\n    cli.main([{command!r}, '--help'])\nexcept SystemExit as stop:\n    assert stop.code == 0\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert f"riboloop-bench analysis {command}" in out.stdout


def test_missing_inputs_are_usage_errors(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stop:  # the embedding gate needs a width
        cli.main(["verify-folding", "--data-dir", "d", "--run-dir", "r", "--models", "M"])
    assert stop.value.code == 2
