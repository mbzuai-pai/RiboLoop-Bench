"""Gather units that ran in separate run directories into one output root, verifying their provenance."""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from riboloop_bench.common.io import write_json_atomic
from riboloop_bench.common.provenance import sha256_file
from riboloop_bench.rnatype.manifest import UnitSpec
from riboloop_bench.rnatype.sharding import shard_name


@dataclass(frozen=True)
class RunLocation:
    """Private mapping from one unit to its canonical Run directory."""

    unit_index: int
    unit_id: str
    run_id: str
    run_dir: Path


def load_run_table(path: str | Path) -> list[RunLocation]:
    """Read a private tab-separated unit/Run mapping."""

    rows: list[RunLocation] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"unit_index", "unit_id", "run_id", "run_dir"}
        if reader.fieldnames is None or required - set(reader.fieldnames):
            raise ValueError(f"run table is missing fields: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            run_dir = Path(str(row["run_dir"])).expanduser()
            if not run_dir.is_absolute():
                raise ValueError("private run table requires absolute Run directories")
            rows.append(
                RunLocation(
                    unit_index=int(row["unit_index"]),
                    unit_id=str(row["unit_id"]),
                    run_id=str(row["run_id"]),
                    run_dir=run_dir,
                )
            )
    if [row.unit_index for row in rows] != list(range(len(rows))):
        raise ValueError("run table indices must be contiguous and ordered")
    if len({row.unit_id for row in rows}) != len(rows) or len({row.run_id for row in rows}) != len(rows):
        raise ValueError("run table unit IDs and Run IDs must be unique")
    return rows


def _copy_verified(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_file() and sha256_file(destination) == sha256_file(source):
            return
        raise FileExistsError(f"collector refuses to overwrite different output: {destination}")
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    if sha256_file(destination) != sha256_file(source):
        raise RuntimeError(f"collected file checksum mismatch: {destination}")


def _unit_artifacts(unit: UnitSpec) -> list[Path]:
    stem = shard_name(unit.shard_index, unit.shard_count)
    if unit.task == "rna_type":
        base = Path("embeddings") / unit.model_alias / "shards"
        return [base / f"{stem}.npz", base / f"{stem}.json"]
    if unit.task == "long_context":
        base = Path("long_context") / unit.model_alias / "shards"
        return [base / f"{stem}.jsonl", base / f"{stem}.json"]
    raise ValueError(f"unsupported unit task: {unit.task}")


def collect_runs(
    units: Sequence[UnitSpec],
    run_locations: Sequence[RunLocation],
    destination_root: str | Path,
) -> dict[str, Any]:
    """Collect only provenance-matching complete unit outputs."""

    if len(units) != len(run_locations):
        raise ValueError("run table does not cover the complete unit manifest")
    destination = Path(destination_root)
    run_ids: list[str] = []
    copied = 0
    for unit, location in zip(units, run_locations, strict=True):
        if location.unit_index != unit.unit_index or location.unit_id != unit.unit_id:
            raise ValueError(f"run table does not match unit index {unit.unit_index}")
        output_root = location.run_dir / "outputs"
        state_path = output_root / "units" / unit.unit_id / "state.json"
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        state = json.loads(state_path.read_text(encoding="utf-8"))
        expected = {
            "unit_id": unit.unit_id,
            "unit_index": unit.unit_index,
            "state": "complete",
            "suite_sha256": unit.suite_sha256,
            "protocol_sha256": unit.protocol_sha256,
            "upstream_commit": unit.upstream_commit,
            "model_alias": unit.model_alias,
            "model_revision": unit.model_revision,
            "inference_k": unit.inference_k,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"Run {location.run_id} has stale unit state field {key}")
        _copy_verified(state_path, destination / "units" / unit.unit_id / "state.json")
        copied += 1
        for relative in _unit_artifacts(unit):
            _copy_verified(output_root / relative, destination / relative)
            copied += 1
        run_ids.append(location.run_id)
    report = {
        "state": "complete",
        "unit_count": len(units),
        "files_collected": copied,
        "run_ids": run_ids,
        "suite_sha256": units[0].suite_sha256 if units else None,
        "protocol_sha256": units[0].protocol_sha256 if units else None,
        "upstream_commit": units[0].upstream_commit if units else None,
    }
    write_json_atomic(destination / "collection.json", report)
    return report
