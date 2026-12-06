"""Execute units: one model over one shard of the assay list each.

The worker refuses to start when a unit's fingerprints disagree with the current
configuration, writes a ``running`` state before touching the accelerator, and replaces it
with a terminal state. A failure record carries the exception type but not its message,
because an exception message routinely contains a filesystem path and portable evidence
must stay path-free.
"""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from riboloop_bench.common.config import ConfigError
from riboloop_bench.common.io import write_json_atomic
from riboloop_bench.common.provenance import sha256_file
from riboloop_bench.common.sharding import shard_bounds
from riboloop_bench.models import build_adapter
from riboloop_bench.models.spec import ModelSpec
from riboloop_bench.rnagym.assays import (
    AssayReference,
    assay_table_path,
    load_assay_table,
    load_reference_sheet,
    summarize_references,
)
from riboloop_bench.rnagym.config import Suite
from riboloop_bench.rnagym.manifest import UnitSpec
from riboloop_bench.rnagym.provenance import runtime_summary
from riboloop_bench.rnagym.scoring import (
    AUTOREGRESSIVE,
    MASKED_MARGINALS,
    MASKED_MARGINALS_VARIANT,
    WT_MARGINALS,
    AssayScoreResult,
    attach_scores,
    score_assay_autoregressive,
    score_assay_masked,
    score_assay_variant_masked,
    score_assay_wild_type,
)


class WorkerError(RuntimeError):
    """Raised when a unit cannot be executed as specified."""


def load_batch_overrides(path: str | Path | None) -> dict[str, int]:
    """Load host-tuned batch sizes from a sweep report or a plain alias-to-size mapping.

    Accepts the full report written by ``riboloop-bench rnagym batch-sizes`` as well as a bare
    mapping, so a tuning run can be consumed directly without a transcription step.
    """
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    models = document.get("models") if isinstance(document, Mapping) else None
    if isinstance(models, Mapping):
        overrides: dict[str, int] = {}
        for alias, entry in models.items():
            recommendation = entry.get("recommendation") if isinstance(entry, Mapping) else None
            if isinstance(recommendation, Mapping) and isinstance(recommendation.get("batch_size"), int):
                overrides[str(alias)] = int(recommendation["batch_size"])
        return overrides
    return {str(alias): int(value) for alias, value in document.items() if isinstance(value, int)}


def verify_unit(suite: Suite, unit: UnitSpec) -> ModelSpec:
    """Check a unit against the current configuration before any weights are loaded.

    Raises:
        ConfigError: When any fingerprint, the upstream commit, the model revision, or the
            loop count disagrees with the current configuration.
    """
    if unit.suite_sha256 != suite.fingerprint:
        raise ConfigError(f"{unit.unit_id}: suite fingerprint changed since the manifest was generated")
    if unit.protocol_sha256 != suite.protocol.fingerprint:
        raise ConfigError(f"{unit.unit_id}: protocol fingerprint changed since the manifest was generated")
    if unit.models_sha256 != suite.registry.fingerprint:
        raise ConfigError(f"{unit.unit_id}: model registry changed since the manifest was generated")
    if unit.upstream_commit != suite.protocol.upstream_commit:
        raise ConfigError(f"{unit.unit_id}: upstream commit changed since the manifest was generated")
    spec = suite.registry.get(unit.model_alias)
    if spec.revision != unit.model_revision:
        raise ConfigError(f"{unit.unit_id}: model revision changed from {unit.model_revision} to {spec.revision}")
    if spec.inference_k != unit.inference_k:
        raise ConfigError(f"{unit.unit_id}: inference_k changed from {unit.inference_k} to {spec.inference_k}")
    if spec.scoring_mode != unit.scoring_mode:
        raise ConfigError(f"{unit.unit_id}: scoring mode changed from {unit.scoring_mode} to {spec.scoring_mode}")
    return spec


def shard_references(
    references: Sequence[AssayReference], unit: UnitSpec, *, assay_limit: int | None
) -> list[AssayReference]:
    """Select the assays this unit owns.

    Raises:
        WorkerError: When the reference sheet no longer covers the unit's shard.
    """
    available = references[:assay_limit] if assay_limit else list(references)
    bounds = shard_bounds(len(available), unit.shard_count, unit.shard_index)
    if (bounds.start, bounds.stop) != (unit.assay_start, unit.assay_stop):
        raise WorkerError(
            f"{unit.unit_id}: shard bounds moved from "
            f"[{unit.assay_start}, {unit.assay_stop}) to [{bounds.start}, {bounds.stop})"
        )
    return list(available[bounds.start : bounds.stop])


def unit_paths(run_dir: str | Path, unit: UnitSpec, alias: str) -> tuple[Path, Path]:
    """Return the unit's state directory and its prediction directory."""
    root = Path(run_dir)
    return root / "units" / unit.unit_id, root / "predictions" / alias


def run_unit(
    suite: Suite,
    unit: UnitSpec,
    *,
    run_dir: str | Path,
    assays_dir: str | Path,
    upstream: str | Path | None = None,
    device: str | None = None,
    require_single_gpu: bool = False,
    skip_existing: bool = True,
    variant_limit: int | None = None,
    batch_overrides: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Score one unit and write its predictions and terminal state.

    Args:
        suite: The loaded suite; its fingerprints must match the unit.
        unit: The unit to execute.
        run_dir: Directory receiving unit state and prediction files.
        assays_dir: Directory of per-assay variant tables named ``<DMS_ID>.csv``.
        upstream: The RNAGym checkout. ``None`` locates the pinned submodule through
            :func:`riboloop_bench.common.paths.resolve_checkout`, which honours
            ``RIBOLOOP_BENCH_VENDOR``.
        device: Explicit device, or ``None`` to use the single visible accelerator.
        require_single_gpu: Enforce exactly one visible accelerator, as a formal run must.
        skip_existing: Leave an assay alone when its prediction file already exists, which
            is what makes a unit resumable after an interruption.
        variant_limit: Score at most this many variants per assay; smoke suites only.
        batch_overrides: Host-tuned batch sizes keyed by model alias. Batch size affects
            throughput but not the scores, so it is supplied at run time and recorded as
            provenance rather than being part of the fingerprinted registry.

    Returns:
        The terminal state record.

    Raises:
        ConfigError: On a fingerprint or configuration mismatch.
        WorkerError: When the shard or an input no longer matches the unit.
    """
    spec = verify_unit(suite, unit)
    batch_size = int((batch_overrides or {}).get(spec.alias, spec.batch_size))
    if batch_size < 1:
        raise WorkerError(f"{unit.unit_id}: batch size override must be positive, got {batch_size}")
    state_dir, prediction_dir = unit_paths(run_dir, unit, spec.alias)
    state_path = state_dir / "state.json"

    reference_path = suite.protocol.reference_sheet_path(upstream)
    digest = sha256_file(reference_path)
    if digest != suite.protocol.reference_sheet.sha256:
        raise WorkerError(f"{unit.unit_id}: reference sheet checksum does not match the locked protocol")

    references = load_reference_sheet(reference_path, expected_rows=suite.protocol.expected_assays)
    owned = shard_references(references, unit, assay_limit=suite.assay_limit)
    runtime = runtime_summary(require_single_gpu=require_single_gpu)

    base_record: dict[str, Any] = {
        **unit.to_dict(),
        "assays": [reference.dms_id for reference in owned],
        "reference_summary": summarize_references(owned),
        "runtime": runtime,
        "batch_size_used": batch_size,
        "batch_size_declared": spec.batch_size,
    }
    write_json_atomic(state_path, {**base_record, "state": "running", "started_at": _now()})

    started = time.monotonic()
    try:
        adapter = build_adapter(spec, device=device)
        try:
            results = _score_shard(
                spec,
                owned,
                adapter,
                assays_dir=Path(assays_dir),
                prediction_dir=prediction_dir,
                skip_existing=skip_existing,
                variant_limit=variant_limit or suite.variant_limit,
                batch_size=batch_size,
            )
        finally:
            adapter.close()
        record = {
            **base_record,
            "state": "complete",
            "finished_at": _now(),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "adapter": adapter.safe_metadata(),
            "assay_results": results,
        }
    except BaseException as error:
        write_json_atomic(
            state_path,
            {
                **base_record,
                "state": "failed",
                "finished_at": _now(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "error_type": type(error).__name__,
            },
        )
        raise

    write_json_atomic(state_path, record)
    return record


def run_units(
    suite: Suite,
    units: Sequence[UnitSpec],
    *,
    run_dir: str | Path,
    assays_dir: str | Path,
    upstream: str | Path | None = None,
    device: str | None = None,
    require_single_gpu: bool = False,
    skip_existing: bool = True,
    batch_overrides: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Run units in order on one accelerator and return one outcome per unit.

    A failing unit does not stop the walk: its terminal state is recorded, its traceback goes to
    stderr, and the next unit starts, so one unavailable model cannot cost the whole campaign.
    An interrupt records the running unit as failed and stops.
    """
    outcomes: list[dict[str, Any]] = []
    for unit in units:
        started = time.monotonic()
        print(f"[run ] {unit.unit_id}", flush=True)
        try:
            record = run_unit(
                suite,
                unit,
                upstream=upstream,
                run_dir=run_dir,
                assays_dir=assays_dir,
                device=device,
                require_single_gpu=require_single_gpu,
                batch_overrides=batch_overrides,
                skip_existing=skip_existing,
            )
        except BaseException as error:  # noqa: BLE001 - one model must not end the campaign
            traceback.print_exc()
            outcomes.append(
                {
                    "unit_id": unit.unit_id,
                    "model_alias": unit.model_alias,
                    "state": "failed",
                    "error_type": type(error).__name__,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                }
            )
            print(f"[fail] {unit.unit_id}: {type(error).__name__}", flush=True)
            if isinstance(error, KeyboardInterrupt):
                break
            continue
        scored = sum(int(entry.get("scored", 0)) for entry in record.get("assay_results", []))
        outcomes.append(
            {
                "unit_id": unit.unit_id,
                "model_alias": unit.model_alias,
                "state": "complete",
                "scored_variants": scored,
                "elapsed_seconds": record.get("elapsed_seconds"),
            }
        )
        print(f"[ok  ] {unit.unit_id}: {scored} variants scored", flush=True)
    return outcomes


def _score_shard(
    spec: ModelSpec,
    references: Sequence[AssayReference],
    adapter: Any,
    *,
    assays_dir: Path,
    prediction_dir: Path,
    skip_existing: bool,
    variant_limit: int | None,
    batch_size: int,
) -> list[dict[str, Any]]:
    prediction_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for reference in references:
        destination = prediction_dir / f"{reference.dms_id}.csv"
        if skip_existing and destination.is_file():
            records.append({"dms_id": reference.dms_id, "state": "reused"})
            continue

        source = assay_table_path(assays_dir, reference.dms_id)
        if source is None:
            records.append({"dms_id": reference.dms_id, "state": "missing_assay"})
            continue

        frame = load_assay_table(source)
        if variant_limit:
            frame = frame.head(variant_limit).copy()

        result = _score_one(spec, reference, frame, adapter, batch_size=batch_size)
        attach_scores(frame, result, spec.score_column).to_csv(destination, index=False)
        records.append({**result.as_provenance(), "state": "scored"})
    return records


def _score_one(
    spec: ModelSpec, reference: AssayReference, frame: Any, adapter: Any, *, batch_size: int
) -> AssayScoreResult:
    if spec.scoring_mode == MASKED_MARGINALS:
        return score_assay_masked(reference, frame, adapter, batch_size=batch_size)
    if spec.scoring_mode == MASKED_MARGINALS_VARIANT:
        # One pass per mutated position rather than per variant, deduplicated across
        # variants that share a masked context.
        return score_assay_variant_masked(reference, frame, adapter, batch_size=batch_size)
    if spec.scoring_mode == WT_MARGINALS:
        # The cost is one forward pass per *distinct window*, not per variant, but those
        # windows are still batched — a long assay has nearly one window per variant.
        return score_assay_wild_type(reference, frame, adapter, batch_size=batch_size)
    if spec.scoring_mode == AUTOREGRESSIVE:
        return score_assay_autoregressive(reference, frame, adapter, batch_size=batch_size)
    raise WorkerError(f"{spec.alias}: unsupported scoring mode {spec.scoring_mode!r}")


def _now() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
