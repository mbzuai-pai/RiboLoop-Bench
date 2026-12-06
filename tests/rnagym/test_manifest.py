"""Unit-matrix generation and manifest round-tripping."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from riboloop_bench.common.config import ConfigError
from riboloop_bench.rnagym.config import load_suite
from riboloop_bench.rnagym.manifest import generate_units, load_manifest, write_execution_plan, write_manifest


def test_generated_units_carry_every_fingerprint(configs: Path) -> None:
    """Each unit binds itself to the suite, protocol, registry, and upstream commit."""
    suite = load_suite(configs / "suites" / "full.yaml")
    units = generate_units(suite)
    assert len(units) == suite.expected_units == len(suite.model_aliases)
    assert len({unit.unit_id for unit in units}) == len(units)
    for unit in units:
        assert unit.suite_sha256 == suite.fingerprint
        assert unit.protocol_sha256 == suite.protocol.fingerprint
        assert unit.models_sha256 == suite.registry.fingerprint
        assert unit.upstream_commit == suite.protocol.upstream_commit
        assert unit.assay_stop > unit.assay_start


def test_riboloop_units_record_their_loop_count(configs: Path) -> None:
    """A K-elastic model's loop count travels with the unit."""
    units = generate_units(load_suite(configs / "suites" / "full.yaml"))
    riboloop = [unit for unit in units if unit.model_alias.startswith("Riboloop")]
    assert riboloop
    assert all(unit.inference_k == 12 for unit in riboloop)
    assert all(unit.inference_k is None for unit in units if unit.model_alias.startswith("evo2"))


def test_manifest_round_trips(configs: Path, tmp_path: Path) -> None:
    """A written manifest reloads to identical units."""
    suite = load_suite(configs / "suites" / "smoke.yaml")
    units = generate_units(suite)
    path = write_manifest(units, tmp_path / "units.jsonl")
    assert [unit.to_dict() for unit in load_manifest(path)] == [unit.to_dict() for unit in units]


def test_manifest_rejects_reordered_units(configs: Path, tmp_path: Path) -> None:
    """A manifest whose indices are out of order is refused."""
    units = generate_units(load_suite(configs / "suites" / "smoke.yaml"))
    path = tmp_path / "shuffled.jsonl"
    records = [unit.to_dict() for unit in units]
    records.reverse()
    path.write_text("\n".join(json.dumps(record, sort_keys=True) for record in records), encoding="utf-8")
    with pytest.raises(ConfigError, match="out of order"):
        load_manifest(path)


def test_execution_plan_groups_units_by_model(configs: Path, tmp_path: Path) -> None:
    """The serial plan keeps a model's units contiguous so weights load once."""
    suite = load_suite(configs / "suites" / "full.yaml")
    units = generate_units(suite)
    path = write_execution_plan(units, tmp_path / "plan.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["unit_count"] == len(units)
    assert payload["execution"] == "serial"
    assert payload["gpu_slots"] == 1
    assert [block["model_alias"] for block in payload["model_blocks"]] == list(suite.model_aliases)
    assert [index for block in payload["model_blocks"] for index in block["unit_indices"]] == list(range(len(units)))
