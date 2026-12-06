"""Deterministic unit matrix for a zero-shot fitness campaign.

A unit is one model over one contiguous shard of the assay list. Shards exist so a long
model can be interrupted and resumed at a shard boundary on a single-GPU host; a suite
that shards once per model is the normal case.

Every unit carries the protocol, registry, and suite fingerprints plus the upstream
commit. The worker refuses to run, and the collector refuses to gather, when a unit's
fingerprints disagree with the current configuration, which is what makes a stale result
structurally impossible to aggregate rather than merely unlikely.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from riboloop_bench.common.config import ConfigError
from riboloop_bench.common.io import write_json_atomic, write_jsonl
from riboloop_bench.common.provenance import fingerprint
from riboloop_bench.common.sharding import shard_bounds, slug
from riboloop_bench.rnagym.config import Suite

TASK = "fitness"


@dataclass(frozen=True)
class UnitSpec:
    """One atomic, independently runnable and resumable unit of work."""

    unit_index: int
    unit_id: str
    task: str
    model_alias: str
    model_family: str
    scoring_mode: str
    model_revision: str | None
    inference_k: int | None
    shard_index: int
    shard_count: int
    assay_start: int
    assay_stop: int
    suite: str
    suite_sha256: str
    protocol_sha256: str
    models_sha256: str
    upstream_commit: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record."""
        return asdict(self)


def generate_units(suite: Suite) -> list[UnitSpec]:
    """Generate the campaign's unit matrix in a stable, model-major order.

    Raises:
        ConfigError: When the generated count disagrees with the suite's declaration or a
            unit id is not unique.
    """
    total_assays = suite.assay_limit or suite.protocol.expected_assays
    units: list[UnitSpec] = []
    for model in suite.models():
        for shard_index in range(suite.shards_per_model):
            bounds = shard_bounds(total_assays, suite.shards_per_model, shard_index)
            unit_id = f"{TASK}--{slug(model.alias)}--shard-{shard_index:02d}-of-{suite.shards_per_model:02d}"
            units.append(
                UnitSpec(
                    unit_index=len(units),
                    unit_id=unit_id,
                    task=TASK,
                    model_alias=model.alias,
                    model_family=model.family,
                    scoring_mode=model.scoring_mode,
                    model_revision=model.revision,
                    inference_k=model.inference_k,
                    shard_index=shard_index,
                    shard_count=suite.shards_per_model,
                    assay_start=bounds.start,
                    assay_stop=bounds.stop,
                    suite=suite.name,
                    suite_sha256=suite.fingerprint,
                    protocol_sha256=suite.protocol.fingerprint,
                    models_sha256=suite.registry.fingerprint,
                    upstream_commit=suite.protocol.upstream_commit,
                )
            )

    if len(units) != suite.expected_units:
        raise ConfigError(f"generated {len(units)} units but the suite declares {suite.expected_units}")
    if len({unit.unit_id for unit in units}) != len(units):
        raise ConfigError("generated duplicate unit ids")
    return units


def write_manifest(units: Sequence[UnitSpec], path: str | Path) -> Path:
    """Write the unit matrix as sorted-key JSONL, one unit per line."""
    return write_jsonl(path, (unit.to_dict() for unit in units))


def load_manifest(path: str | Path) -> list[UnitSpec]:
    """Load a unit manifest and verify that its indices are contiguous and ordered.

    Raises:
        ConfigError: On a malformed line or a non-contiguous index sequence.
    """
    units: list[UnitSpec] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as error:
                raise ConfigError(f"manifest line {line_number + 1} is not valid JSON") from error
            try:
                units.append(UnitSpec(**record))
            except TypeError as error:
                raise ConfigError(f"manifest line {line_number + 1} does not match the unit schema") from error
    for position, unit in enumerate(units):
        if unit.unit_index != position:
            raise ConfigError(f"manifest unit_index {unit.unit_index} is out of order at position {position}")
    return units


def write_execution_plan(units: Sequence[UnitSpec], path: str | Path) -> Path:
    """Write the serial execution plan for a single-accelerator host.

    One GPU means the plan is an order, not a packing: units run one at a time, grouped by
    model so a model's weights are loaded once per contiguous block.
    """
    blocks: list[dict[str, Any]] = []
    for unit in units:
        if not blocks or blocks[-1]["model_alias"] != unit.model_alias:
            blocks.append({"model_alias": unit.model_alias, "unit_ids": [], "unit_indices": []})
        blocks[-1]["unit_ids"].append(unit.unit_id)
        blocks[-1]["unit_indices"].append(unit.unit_index)
    return write_json_atomic(
        path,
        {
            "schema_version": 1,
            "gpu_slots": 1,
            "unit_count": len(units),
            "model_blocks": blocks,
            "execution": "serial",
            "units_sha256": fingerprint([unit.to_dict() for unit in units]),
        },
    )
