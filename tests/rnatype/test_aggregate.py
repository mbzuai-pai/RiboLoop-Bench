"""Aggregation refuses incomplete coverage and suites smaller than the paper's."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from riboloop_bench.rnatype.aggregate import aggregate, require_units_complete
from riboloop_bench.rnatype.config import load_suite
from riboloop_bench.rnatype.manifest import generate_units


def test_every_unit_must_be_complete(repo_root: Path, tmp_path: Path) -> None:
    units = generate_units(load_suite(repo_root / "configs/rnatype/suites/smoke.yaml"), pair_manifest_sha256="b" * 64)
    for unit, state in zip(units[:3], ("complete", "complete", "failed"), strict=True):
        path = tmp_path / "units" / unit.unit_id / "state.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"state": state}), encoding="utf-8")
    with pytest.raises(RuntimeError, match=rf"missing=\['{units[3].unit_id}'\] failed=\['{units[2].unit_id}'\]"):
        require_units_complete(tmp_path, units)


def test_paper_tables_need_the_full_suite(repo_root: Path, tmp_path: Path) -> None:
    suite = load_suite(repo_root / "configs/rnatype/suites/smoke.yaml")
    with pytest.raises(RuntimeError, match="full 90,000-row suite"):
        aggregate(suite, [], output_root=tmp_path, rfam_annotations=tmp_path / "rfam.tsv.gz", pair_manifest=None)
