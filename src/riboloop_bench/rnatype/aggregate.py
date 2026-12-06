"""Aggregation: require every unit complete, merge shards with exact coverage, score, and write the paper tables."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from riboloop_bench.common.download import verify_file
from riboloop_bench.common.io import write_json_atomic
from riboloop_bench.rnatype.config import Suite
from riboloop_bench.rnatype.data import RfamHit, load_rna_type_records, rfam_mapping, write_rfam_mapping
from riboloop_bench.rnatype.long_context import merge_long_context_model
from riboloop_bench.rnatype.manifest import UnitSpec
from riboloop_bench.rnatype.rna_type import analyze_rna_type_model, merge_rna_type_model
from riboloop_bench.rnatype.tables import BASELINES, write_long_context_tables, write_rna_type_table


def require_units_complete(output_root: Path, units: Sequence[UnitSpec]) -> None:
    """Raise unless every unit's ``state.json`` exists and says ``complete``."""
    failed: list[str] = []
    missing: list[str] = []
    for unit in units:
        path = output_root / "units" / unit.unit_id / "state.json"
        if not path.is_file():
            missing.append(unit.unit_id)
        elif json.loads(path.read_text(encoding="utf-8")).get("state") != "complete":
            failed.append(unit.unit_id)
    if missing or failed:
        raise RuntimeError(f"unit coverage is incomplete: missing={missing[:8]} failed={failed[:8]}")


def aggregate(
    suite: Suite,
    units: Sequence[UnitSpec],
    *,
    output_root: str | Path,
    rfam_annotations: str | Path,
    pair_manifest: str | Path | None,
) -> dict[str, Any]:
    """Merge and score every model of a complete full-size suite; write the tables and ``summary.json``."""
    protocol = suite.protocol
    sequences = protocol.data["rna_type_sequences"]
    if suite.rna_type_enabled and suite.rna_type_rows != int(sequences.rows or 0):
        raise RuntimeError("paper-table aggregation requires the full 90,000-row suite")
    output = Path(output_root).resolve()
    require_units_complete(output, units)
    dataset = protocol.checkout / sequences.relative_path
    mapping: list[RfamHit | None] = []
    mapping_path = None
    if suite.rna_type_enabled:
        verify_file(dataset, sequences)
        records = load_rna_type_records(dataset, expected_rows=int(sequences.rows or 0))
        verify_file(rfam_annotations, protocol.data["rfam_annotations"])
        mapping = rfam_mapping(records, rfam_annotations)
        mapping_path = write_rfam_mapping(records, mapping, output / "rna_type/rfam_mapping.csv")
    pair_sha256 = None
    if suite.long_context_enabled:
        mrna = protocol.data["long_context_mrna"]
        verify_file(protocol.checkout / mrna.relative_path, mrna)
        pair_hashes = {unit.pair_manifest_sha256 for unit in units if unit.task == "long_context"}
        if len(pair_hashes) != 1 or None in pair_hashes or pair_manifest is None:
            raise RuntimeError("long-context units do not share one pair-manifest checksum")
        pair_sha256 = pair_hashes.pop()
    measured: list[dict[str, Any]] = []
    capability: list[dict[str, Any]] = []
    for model in protocol.models:
        if suite.rna_type_enabled:
            embeddings, model_records = merge_rna_type_model(
                suite, model=model, dataset_path=dataset, output_root=output
            )
            measured.append(
                analyze_rna_type_model(
                    protocol,
                    model=model,
                    records=model_records,
                    embeddings=embeddings,
                    rfam=mapping,
                    output_root=output,
                    suite_sha256=suite.fingerprint,
                )
            )
        if pair_manifest is not None and pair_sha256 is not None:
            capability.append(
                merge_long_context_model(
                    suite,
                    model=model,
                    pair_manifest=pair_manifest,
                    output_root=output,
                    expected_pair_sha256=pair_sha256,
                )
            )
    if suite.rna_type_enabled:
        write_rna_type_table(BASELINES / "rna_type_paper.yaml", measured, output / "rna_type")
    if suite.long_context_enabled:
        write_long_context_tables(BASELINES / "long_context_paper.yaml", capability, output / "long_context")
    summary = {
        "state": "complete",
        "suite": suite.name,
        "suite_sha256": suite.fingerprint,
        "protocol_sha256": protocol.fingerprint,
        "upstream_commit": protocol.upstream_commit,
        "units": len(units),
        "models": [model.alias for model in protocol.models],
        "tasks": [
            task
            for task, enabled in (("rna_type", suite.rna_type_enabled), ("long_context", suite.long_context_enabled))
            if enabled
        ],
        "rfam_mapping_file": mapping_path.name if mapping_path is not None else None,
    }
    write_json_atomic(output / "summary.json", summary)
    return summary
