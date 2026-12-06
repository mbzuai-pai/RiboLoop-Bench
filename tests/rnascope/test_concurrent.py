"""Independent units share allocated GPUs without losing work after a failure."""

import sys

import pytest

from riboloop_bench.rnascope.concurrent import run_commands


def test_slots_preserve_visibility_threads_and_run_each_unit_once(tmp_path):
    commands = [
        [sys.executable, "-c", 'import os; print(os.environ["CUDA_VISIBLE_DEVICES"], os.environ["OMP_NUM_THREADS"])']
        for _ in range(7)
    ]
    run_commands(commands, ["2", "5"], 2, tmp_path)
    logs = sorted(tmp_path.glob("unit-*.log"))
    assert len(logs) == 7
    assert all(p.read_text().strip() in {"2 1", "5 1"} for p in logs)


def test_failed_unit_does_not_hide_or_discard_remaining_units(tmp_path):
    commands = [[sys.executable, "-c", code] for code in ["raise SystemExit(3)", 'print("finished")']]
    with pytest.raises(RuntimeError, match=r"Failed units: \[0\]"):
        run_commands(commands, ["0"], 1, tmp_path)
    assert (tmp_path / "unit-1.log").read_text().strip() == "finished"


def test_ready_cache_releases_heads_and_failed_cache_does_not(tmp_path):
    ready = tmp_path / "ready"
    feature = [sys.executable, "-c", f"from pathlib import Path; Path({str(ready)!r}).write_text('ready')"]
    failed_feature = [sys.executable, "-c", "raise SystemExit(2)"]
    head = [
        sys.executable,
        "-c",
        f"from pathlib import Path; assert Path({str(ready)!r}).read_text() == 'ready'; print('head_done')",
    ]
    with pytest.raises(RuntimeError, match=r"Failed units: \[1\]"):
        run_commands([feature, failed_feature], ["0", "1"], 2, tmp_path / "logs", followups={0: [head], 1: [head]})
    assert (tmp_path / "logs/unit-2.log").read_text().strip() == "head_done"
    assert not (tmp_path / "logs/unit-3.log").exists()
