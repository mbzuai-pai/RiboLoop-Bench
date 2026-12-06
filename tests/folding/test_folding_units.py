"""The unit runner builds exactly the upstream train/test commands and resumes completed work."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from riboloop_bench.folding import cli, units


class FakeUpstream:
    """Record upstream commands and write the files the real scripts would write."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.cwds: list[Path] = []

    def __call__(self, command: list[str], cwd: Path, check: bool) -> subprocess.CompletedProcess[str]:
        assert check
        self.commands.append(command)
        self.cwds.append(cwd)
        out = Path(command[command.index("--out_path") + 1])
        if command[1] == "src/train_model.py":
            (out / "weights.pmt").write_text("weights")
        else:
            stem = Path(command[command.index("--test_partition_path") + 1]).stem
            (out / f"preds_{stem}.csv").write_text("id,base_pairs\n")
        return subprocess.CompletedProcess(command, 0)


def test_unit_output_dir() -> None:
    root = Path("/runs")
    assert units.unit_output_dir(root, "M", "bprna", None) == root / "M" / "bprna"
    assert units.unit_output_dir(root, "M", "archiveii-kfold", "3") == root / "M" / "archiveii-kfold" / "fold-3"


@pytest.mark.parametrize(
    ("unit", "dataset"),
    [("archiveii-kfold", "ArchiveII"), ("archiveii-famfold", "ArchiveII"), ("bprna", "bpRNA"), ("pdb-rna", "PDB-RNA")],
)
def test_embedding_dataset(unit: str, dataset: str) -> None:
    assert units.embedding_dataset(unit) == dataset


def test_unit_commands_match_released_protocol(
    fake_upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (fake_upstream / "data" / "embeddings" / "Riboloop-10M-Base_PDB-RNA.h5").write_text("")
    fake = FakeUpstream()
    monkeypatch.setattr(units.subprocess, "run", fake)

    output = units.run_unit("Riboloop-10M-Base", "pdb-rna", None, tmp_path / "runs")

    assert output == (tmp_path / "runs" / "Riboloop-10M-Base" / "pdb-rna").resolve()
    assert fake.cwds == [fake_upstream.resolve()] * 2
    assert fake.commands == [
        [
            sys.executable,
            "src/train_model.py",
            "--emb",
            "Riboloop-10M-Base_PDB-RNA",
            "--train_partition_path",
            str(output / "partitions" / "train.csv"),
            "--batch_size",
            "4",
            "--max_epochs",
            "15",
            "--lr",
            "0.0001",
            "--out_path",
            str(output),
            "--seed",
            "42",
            "--require_gpu",
        ],
        [
            sys.executable,
            "src/test_model.py",
            "--emb",
            "Riboloop-10M-Base_PDB-RNA",
            "--test_partition_path",
            str(output / "partitions" / "test.csv"),
            "--batch_size",
            "4",
            "--out_path",
            str(output),
            "--weights_path",
            str(output / "weights.pmt"),
            "--seed",
            "42",
            "--require_gpu",
        ],
    ]
    assert pd.read_csv(output / "partitions" / "train.csv").id.tolist() == ["r1", "r2"]
    assert pd.read_csv(output / "partitions" / "test.csv").id.tolist() == ["r3"]

    # A completed unit is not retrained or retested.
    units.run_unit("Riboloop-10M-Base", "pdb-rna", None, tmp_path / "runs")
    assert len(fake.commands) == 2


def test_missing_embeddings_fail_before_upstream_runs(
    fake_upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeUpstream()
    monkeypatch.setattr(units.subprocess, "run", fake)
    with pytest.raises(FileNotFoundError, match="Embeddings not found"):
        units.run_unit("Riboloop-10M-Base", "pdb-rna", None, tmp_path)
    assert fake.commands == []


def test_silent_upstream_exit_is_an_error(fake_upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (fake_upstream / "data" / "embeddings" / "M_PDB-RNA.h5").write_text("")

    def exits_without_output(command: list[str], cwd: Path, check: bool) -> Any:
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(units.subprocess, "run", exits_without_output)
    with pytest.raises(RuntimeError, match="without writing"):
        units.run_unit("M", "pdb-rna", None, tmp_path)


def test_cli_takes_training_defaults_from_config(fake_upstream: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_unit(*args: Any, **kwargs: Any) -> Path:
        captured.update(kwargs, args=args)
        return Path()

    monkeypatch.setattr(units, "run_unit", fake_run_unit)
    command = ["unit", "--model", "M", "--unit", "bprna", "--run-dir", "out"]
    cli.main([*command, "--seed", "7"])
    assert captured["args"] == ("M", "bprna", None, Path("out"))
    assert (captured["batch_size"], captured["epochs"], captured["learning_rate"], captured["seed"]) == (4, 15, 1e-4, 7)
    assert captured["require_gpu"] is True  # like campaign, a unit refuses CPU unless asked
    cli.main([*command, "--no-require-gpu"])
    assert captured["require_gpu"] is False
