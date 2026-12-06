"""One unit on one accelerator, with an atomic, path-neutral state record; and the runtime preflight."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from riboloop_bench.common.download import verify_file
from riboloop_bench.common.io import write_json_atomic
from riboloop_bench.rnatype.config import Protocol, Suite
from riboloop_bench.rnatype.long_context import extract_long_context_shard
from riboloop_bench.rnatype.manifest import UnitSpec
from riboloop_bench.rnatype.model import load_encoder
from riboloop_bench.rnatype.rna_type import extract_rna_type_shard


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def runtime_summary(*, require_rocm: bool) -> dict[str, Any]:
    """Return safe accelerator metadata and enforce the formal one-ROCm-accelerator prerequisite."""
    available = torch.cuda.is_available()
    count = torch.cuda.device_count() if available else 0
    hip = torch.version.hip
    if require_rocm and (not available or not hip or count != 1):
        raise RuntimeError(
            "formal worker requires exactly one visible ROCm accelerator: "
            f"available={available} hip={hip} count={count}"
        )
    return {
        "torch_version": torch.__version__,
        "rocm_version": hip,
        "accelerator_available": available,
        "visible_accelerators": count,
        "formal_rocm_required": require_rocm,
    }


def run_unit(
    suite: Suite,
    unit: UnitSpec,
    *,
    output_root: str | Path,
    pair_manifest: str | Path | None = None,
    require_rocm: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Run one manifest unit and persist its terminal state in ``units/<unit_id>/state.json``."""
    protocol = suite.protocol
    if unit.suite_sha256 != suite.fingerprint or unit.protocol_sha256 != protocol.fingerprint:
        raise ValueError("unit provenance does not match the loaded suite")
    model = protocol.model(unit.model_alias)
    if unit.upstream_commit != protocol.upstream_commit or unit.inference_k != model.k:
        raise ValueError("unit upstream/K provenance is stale")
    if model.revision != unit.model_revision:
        raise ValueError("unit model revision is stale")
    root = Path(output_root)
    state_path = root / "units" / unit.unit_id / "state.json"
    state: dict[str, Any] = {
        "unit_id": unit.unit_id,
        "unit_index": unit.unit_index,
        "task": unit.task,
        "model_alias": unit.model_alias,
        "model_revision": unit.model_revision,
        "inference_k": unit.inference_k,
        "shard_index": unit.shard_index,
        "shard_count": unit.shard_count,
        "suite_sha256": unit.suite_sha256,
        "protocol_sha256": unit.protocol_sha256,
        "upstream_commit": unit.upstream_commit,
        "state": "running",
        "started_at": _utc_now(),
        "runtime": runtime_summary(require_rocm=require_rocm),
    }
    write_json_atomic(state_path, state)
    started = time.monotonic()
    try:
        if unit.task == "rna_type":
            dataset = protocol.checkout / protocol.data["rna_type_sequences"].relative_path
            verify_file(dataset, protocol.data["rna_type_sequences"])
            artifact = extract_rna_type_shard(
                suite, model=model, shard_index=unit.shard_index, dataset_path=dataset, output_root=root, device=device
            )
        elif unit.task == "long_context":
            mrna = protocol.data["long_context_mrna"]
            verify_file(protocol.checkout / mrna.relative_path, mrna)
            if unit.pair_manifest_sha256 is None or pair_manifest is None:
                raise ValueError("long-context unit needs a pair manifest and its checksum")
            artifact = extract_long_context_shard(
                suite,
                model=model,
                shard_index=unit.shard_index,
                pair_manifest=pair_manifest,
                output_root=root,
                device=device,
                expected_pair_sha256=unit.pair_manifest_sha256,
            )
        else:
            raise ValueError(f"unsupported unit task: {unit.task}")
        state.update(
            state="complete",
            finished_at=_utc_now(),
            elapsed_seconds=time.monotonic() - started,
            artifact_kind=artifact.suffix.lstrip("."),
        )
        if torch.cuda.is_available():
            state["runtime"]["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        write_json_atomic(state_path, state)
        return state
    except Exception as exc:
        state.update(
            state="failed",
            finished_at=_utc_now(),
            elapsed_seconds=time.monotonic() - started,
            error_type=type(exc).__name__,
            error_message=type(exc).__name__,
        )
        write_json_atomic(state_path, state)
        raise


def check_runtime(
    protocol: Protocol, aliases: Sequence[str] | None = None, *, require_rocm: bool = False, sequence_length: int = 12
) -> dict[str, Any]:
    """Load each selected protocol model and encode one short sequence: a preflight before units run.

    Uses the first visible accelerator, else the CPU.
    """
    if sequence_length < 1:
        raise ValueError("sequence length must be positive")
    runtime = runtime_summary(require_rocm=require_rocm)
    accelerator = torch.cuda.is_available()
    sequence = ("ACGU" * ((sequence_length + 3) // 4))[:sequence_length]
    rows = []
    for alias in aliases or [model.alias for model in protocol.models]:
        encoder = load_encoder(protocol.model(alias), device="cuda:0" if accelerator else "cpu")
        try:
            vector = encoder.mean_pool_batch([sequence])
            rows.append(
                {
                    **encoder.safe_metadata(),
                    "output_shape": list(vector.shape),
                    "sequence_length": sequence_length,
                    "finite": bool(torch.isfinite(torch.from_numpy(vector)).all()),
                }
            )
        finally:
            encoder.close()
    return {"state": "pass", "runtime": runtime, "models": rows}
