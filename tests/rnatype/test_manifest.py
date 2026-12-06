"""Unit manifests, resource plans and the pair file the long-context units name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from riboloop_bench.rnatype import cli
from riboloop_bench.rnatype.config import load_suite
from riboloop_bench.rnatype.manifest import (
    generate_units,
    load_manifest,
    pair_manifest_of,
    write_manifest,
    write_resource_plan,
)


def test_full_manifest_is_exactly_three_eight_task_groups(repo_root: Path, tmp_path: Path) -> None:
    suite = load_suite(repo_root / "configs/rnatype/suites/full.yaml")
    units = generate_units(suite, pair_manifest_sha256="a" * 64)
    assert len(units) == 24
    assert sum(unit.task == "rna_type" for unit in units) == 16
    assert sum(unit.task == "long_context" for unit in units) == 8
    assert {unit.pair_manifest for unit in units if unit.task == "long_context"} == {"native-capability-pairs.jsonl"}
    manifest = write_manifest(units, tmp_path / "manifest.jsonl")
    assert load_manifest(manifest) == units
    plan_path = write_resource_plan(units, tmp_path / "plan.json", group_size=8)
    plan = json.loads(plan_path.read_text())
    assert plan["group_count"] == 3
    assert [len(group["unit_indices"]) for group in plan["groups"]] == [8, 8, 8]


def test_rna_type_only_suite_is_24_independent_one_gpu_units(repo_root: Path) -> None:
    suite = load_suite(repo_root / "configs/rnatype/suites/rna_type_24x1.yaml")
    units = generate_units(suite)
    assert len(units) == 24
    assert all(unit.task == "rna_type" for unit in units)
    assert sum(unit.model_alias == "Riboloop-10M-Base" for unit in units) == 12
    assert sum(unit.model_alias == "Riboloop-100M-Base" for unit in units) == 12
    assert {unit.shard_count for unit in units} == {12}
    assert all(unit.pair_manifest is None for unit in units)
    assert all(unit.pair_manifest_sha256 is None for unit in units)
    assert suite.group_size == 1
    assert suite.expected_groups == 24


def test_rna_type_only_manifest_does_not_generate_long_context_pairs(
    repo_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pair_output = tmp_path / "should-not-exist.jsonl"
    suite = str(repo_root / "configs/rnatype/suites/rna_type_24x1.yaml")
    plan = ["--output", str(tmp_path / "units.jsonl"), "--resource-plan", str(tmp_path / "plan.json")]
    assert cli.main(["manifest", "--suite", suite, *plan, "--pair-manifest", str(pair_output)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["units"] == 24
    assert summary["pair_records"] == 0
    assert summary["pair_groups"] == 0
    assert summary["pair_manifest_sha256"] is None
    assert not pair_output.exists()
    assert pair_manifest_of(tmp_path / "units.jsonl", load_manifest(tmp_path / "units.jsonl")) is None


def test_long_context_units_name_their_pair_file_beside_the_manifest(repo_root: Path, tmp_path: Path) -> None:
    units = generate_units(load_suite(repo_root / "configs/rnatype/suites/smoke.yaml"), pair_manifest_sha256="c" * 64)
    assert pair_manifest_of(tmp_path / "m.jsonl", units) == tmp_path.resolve() / "native-capability-pairs.jsonl"


def test_a_group_rank_runs_unit_group_times_size_plus_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLURM_LOCALID", raising=False)
    monkeypatch.setenv("LOCAL_RANK", "3")
    assert cli._local_rank(4) == 3
    monkeypatch.setenv("SLURM_LOCALID", "4")
    with pytest.raises(SystemExit, match="invalid local rank 4"):
        cli._local_rank(4)
