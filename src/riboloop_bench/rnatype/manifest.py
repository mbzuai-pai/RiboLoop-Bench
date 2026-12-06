"""The unit manifest of a suite (one model, task and shard per unit) and its resource plan."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from riboloop_bench.common.io import read_jsonl, write_json_atomic, write_jsonl
from riboloop_bench.common.provenance import fingerprint, sha256_file
from riboloop_bench.common.sharding import slug
from riboloop_bench.rnatype.config import CONFIGS, Suite
from riboloop_bench.rnatype.long_context import generate_upstream_pairs
from riboloop_bench.rnatype.sharding import shard_name

PAIR_CONFIG = CONFIGS / "long_context_native.yaml"
"""Upstream pair-generator config with the native-capability and smoke profiles."""


@dataclass(frozen=True)
class UnitSpec:
    """One independent one-GPU evaluation unit."""

    unit_index: int
    unit_id: str
    task: str
    model_alias: str
    model_revision: str
    inference_k: int
    shard_index: int
    shard_count: int
    suite: str
    suite_sha256: str
    protocol_sha256: str
    upstream_commit: str
    pair_manifest: str | None = None
    """Long-context pair file, relative to the manifest's directory."""
    pair_manifest_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_units(
    suite: Suite,
    *,
    pair_manifest: str = "native-capability-pairs.jsonl",
    pair_manifest_sha256: str | None = None,
) -> list[UnitSpec]:
    """The locked model x task x shard matrix: every model's RNA-Type shards, then its long-context shards."""
    tasks = []
    if suite.rna_type_enabled:
        tasks.append(("rna_type", suite.rna_type_shards_per_model))
    if suite.long_context_enabled:
        if pair_manifest_sha256 is None or len(pair_manifest_sha256) != 64:
            raise ValueError("long-context units require a 64-character pair-manifest SHA-256")
        tasks.append(("long_context", suite.long_context_shards_per_model))
    units: list[UnitSpec] = []
    for task, count in tasks:
        long_context = task == "long_context"
        for model in suite.protocol.models:
            for shard_index in range(count):
                units.append(
                    UnitSpec(
                        unit_index=len(units),
                        unit_id=f"{task}--{slug(model.alias)}--{shard_name(shard_index, count)}",
                        task=task,
                        model_alias=model.alias,
                        model_revision=model.revision,
                        inference_k=model.k,
                        shard_index=shard_index,
                        shard_count=count,
                        suite=suite.name,
                        suite_sha256=suite.fingerprint,
                        protocol_sha256=suite.protocol.fingerprint,
                        upstream_commit=suite.protocol.upstream_commit,
                        pair_manifest=pair_manifest if long_context else None,
                        pair_manifest_sha256=pair_manifest_sha256 if long_context else None,
                    )
                )
    if len(units) != suite.expected_units:
        raise ValueError(f"manifest unit count mismatch: {len(units)} != {suite.expected_units}")
    if len({unit.unit_id for unit in units}) != len(units):
        raise ValueError("manifest unit IDs are not unique")
    return units


def write_manifest(units: Sequence[UnitSpec], path: str | Path) -> Path:
    """Write deterministic JSONL unit specifications."""
    return write_jsonl(path, (unit.to_dict() for unit in units))


def write_resource_plan(units: Sequence[UnitSpec], path: str | Path, *, group_size: int) -> Path:
    """Pack consecutive independent units into groups (one allocation, one GPU per unit)."""
    if group_size < 1:
        raise ValueError("group_size must be positive")
    groups = [
        {
            "group_index": group_index,
            "unit_indices": [unit.unit_index for unit in units[start : start + group_size]],
            "unit_ids": [unit.unit_id for unit in units[start : start + group_size]],
        }
        for group_index, start in enumerate(range(0, len(units), group_size))
    ]
    plan = {
        "schema_version": 1,
        "pattern": "C",
        "group_size": group_size,
        "unit_count": len(units),
        "group_count": len(groups),
        "units_sha256": fingerprint([unit.to_dict() for unit in units]),
        "groups": groups,
    }
    return write_json_atomic(path, plan)


def load_manifest(path: str | Path) -> list[UnitSpec]:
    """Load and validate a unit manifest."""
    units = [UnitSpec(**row) for row in read_jsonl(path)]
    if [unit.unit_index for unit in units] != list(range(len(units))):
        raise ValueError("manifest unit indices are not contiguous and ordered")
    if len({unit.unit_id for unit in units}) != len(units):
        raise ValueError("manifest unit IDs are not unique")
    return units


def pair_manifest_of(manifest: str | Path, units: Sequence[UnitSpec]) -> Path | None:
    """The pair file the manifest's long-context units name (they all name one), or ``None`` without any."""
    names = {unit.pair_manifest for unit in units if unit.task == "long_context"}
    if not names:
        return None
    if len(names) != 1 or None in names:
        raise ValueError("long-context units do not name one pair manifest")
    return Path(manifest).resolve().parent / str(names.pop())


def build_manifest(
    suite: Suite, output: str | Path, resource_plan: str | Path, *, pair_output: str | Path | None = None
) -> dict[str, Any]:
    """Write a suite's unit manifest and resource plan; with long context on, generate the pair file first.

    The pair file (default ``<manifest dir>/<profile>-pairs.jsonl``) must be in or below the manifest's directory,
    so units can name it by a path-neutral relative path.
    """
    manifest = Path(output).resolve()
    pair_reference, pair_sha256, pair_records, pair_groups = "", None, 0, 0
    if suite.long_context_enabled:
        profile = suite.long_context_profile
        pairs = Path(pair_output or manifest.parent / f"{profile.replace('_', '-')}-pairs.jsonl").resolve()
        summary = generate_upstream_pairs(
            checkout=suite.protocol.checkout, config_path=PAIR_CONFIG, profile=profile, output_path=pairs
        )
        settings = suite.protocol.long_context  # smoke: one pair; else pairs per length x lengths
        expected = 1 if profile == "smoke" else len(settings["lengths"]) * int(settings["transcript_pairs_per_length"])
        pair_records, pair_groups = int(summary["records"]), int(summary["pair_groups"])
        if pair_groups != expected:
            raise ValueError(f"unexpected pair-group count {pair_groups} != {expected}")
        try:
            pair_reference = pairs.relative_to(manifest.parent).as_posix()
        except ValueError as exc:
            raise ValueError("pair output must live under the manifest directory (path-neutral provenance)") from exc
        pair_sha256 = sha256_file(pairs)
    units = generate_units(suite, pair_manifest=pair_reference, pair_manifest_sha256=pair_sha256)
    write_manifest(units, manifest)
    write_resource_plan(units, resource_plan, group_size=suite.group_size)
    return {
        "suite": suite.name,
        "suite_sha256": suite.fingerprint,
        "protocol_sha256": suite.protocol.fingerprint,
        "upstream_commit": suite.protocol.upstream_commit,
        "units": len(units),
        "groups": suite.expected_groups,
        "pair_records": pair_records,
        "pair_groups": pair_groups,
        "pair_manifest_sha256": pair_sha256,
    }
