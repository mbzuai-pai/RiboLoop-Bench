"""Native-capability use of the released RIBOSPAN long-context endpoints."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from riboloop_bench.common.io import read_jsonl, write_json_atomic, write_jsonl
from riboloop_bench.common.provenance import sha256_file
from riboloop_bench.common.sharding import shard_bounds
from riboloop_bench.rnatype.config import ModelProtocol, Suite
from riboloop_bench.rnatype.sharding import shard_name

if TYPE_CHECKING:  # the encoders import PyTorch, which pair generation does not need
    from riboloop_bench.rnatype.model import NucleotideEncoder

PROJECT = Path("ribospan_benchmarks/benchmark_projects/Long_Context_Representation_Benchmark")
"""The long-context benchmark inside the RIBOSPAN-FM checkout."""


def generate_upstream_pairs(
    *,
    checkout: Path,
    config_path: str | Path,
    profile: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Run the pinned upstream deterministic pair generator of ``checkout``."""
    output = Path(output_path).resolve()
    command = [
        sys.executable,
        str(checkout / PROJECT / "run_long_context.py"),
        "generate",
        "--config",
        str(Path(config_path).resolve()),
        "--profile",
        profile,
        "--manifest",
        str(output),
        "--output-root",
        str(output.parent / f".{output.stem}-pipeline"),
    ]
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run(command, text=True, capture_output=True, env=environment)
    if completed.returncode != 0:
        raise RuntimeError("upstream pair generator failed: " + (completed.stderr.strip() or completed.stdout.strip()))
    records = load_pair_manifest(output)
    return {
        "output_manifest": output.name,
        "records": len(records),
        "pair_groups": len(group_pair_records(records)),
        "degenerate_controls": sum(bool(record.get("degenerate_control")) for record in records),
    }


PAIR_FIELDS = frozenset(
    {
        "job_id",
        "pair_group_id",
        "seed",
        "length",
        "control_type",
        "sequence",
        "sequence_sha256",
        "motif_start",
        "motif_end",
    }
)


def load_pair_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate the paired structured/native JSONL manifest."""
    records = read_jsonl(path)
    seen_jobs: set[str] = set()
    for number, value in enumerate(records, start=1):
        if PAIR_FIELDS - set(value):
            raise ValueError(f"pair manifest record {number} is missing {sorted(PAIR_FIELDS - set(value))}")
        job_id = str(value["job_id"])
        if job_id in seen_jobs:
            raise ValueError(f"duplicate pair-manifest job_id: {job_id}")
        seen_jobs.add(job_id)
        sequence = str(value["sequence"])
        if len(sequence) != int(value["length"]):
            raise ValueError(f"pair manifest length mismatch at {job_id}")
        if hashlib.sha256(sequence.encode()).hexdigest() != str(value["sequence_sha256"]):
            raise ValueError(f"pair manifest checksum mismatch at {job_id}")
    for group_id, group in group_pair_records(records).items():
        if {str(item["control_type"]) for item in group} != {"structured", "native"}:
            raise ValueError(f"pair group {group_id} does not contain exactly structured/native controls")
        if len({int(item["length"]) for item in group}) != 1:
            raise ValueError(f"pair group {group_id} has unaligned lengths")
    return records


def group_pair_records(
    records: Sequence[Mapping[str, Any]],
) -> OrderedDict[str, list[dict[str, Any]]]:
    """Group pair records in first-appearance order."""

    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for record in records:
        groups.setdefault(str(record["pair_group_id"]), []).append(dict(record))
    return groups


def load_upstream_metrics(checkout: Path) -> ModuleType:
    """The pinned upstream ``metrics.py`` of ``checkout``, imported once."""
    path = checkout / PROJECT / "scripts/metrics.py"
    name = "_ribospan_pinned_long_context_metrics"
    if name in sys.modules:
        return sys.modules[name]
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot load pinned upstream metric module: {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def _stable_seed(*parts: object) -> int:
    text = "\x1f".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def _context_endpoint(rows: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    raw = [row for row in rows if str(row["metric_variant"]) == "raw"]
    separation = [float(row["context_separation"]) for row in raw if row["context_separation"] is not None]
    cross = [float(row["cross_context_same_base_cos"]) for row in raw if row["cross_context_same_base_cos"] is not None]
    if not separation or not cross:
        raise RuntimeError("upstream context endpoint has no valid base estimates")
    return float(np.mean(separation)), float(np.mean(cross))


def evaluate_pair(
    *,
    encoder: NucleotideEncoder,
    structured: Mapping[str, Any],
    native: Mapping[str, Any],
    upstream_metrics: ModuleType,
    representation: str = "final_k12",
) -> dict[str, Any]:
    """Evaluate one exact upstream transcript pair using the encoder's final nucleotide states."""

    structured_sequence = str(structured["sequence"])
    native_sequence = str(native["sequence"])
    if len(structured_sequence) != len(native_sequence):
        raise ValueError("structured/native pair lengths differ")
    states = encoder.encode_batch([structured_sequence, native_sequence])
    motif_start = int(structured["motif_start"])
    motif_end = int(structured["motif_end"])
    context_kwargs = {
        "max_positions_per_context": 512,
        "max_pairs_per_metric": 4096,
        "anisotropy_pairs": 2048,
        "anisotropy_match_base": True,
        "motif_interior_trim": 0,
        "background_exclusion_radius": 8,
    }
    structured_rows, structured_baselines = upstream_metrics.context_cosine_rows(
        (states[0],),
        structured_sequence,
        motif_start,
        motif_end,
        seed=_stable_seed(structured["job_id"], structured["seed"], "context"),
        **context_kwargs,
    )
    native_rows, native_baselines = upstream_metrics.context_cosine_rows(
        (states[1],),
        native_sequence,
        motif_start,
        motif_end,
        seed=_stable_seed(native["job_id"], native["seed"], "context"),
        **context_kwargs,
    )
    structured_separation, structured_cross = _context_endpoint(structured_rows)
    native_separation, _ = _context_endpoint(native_rows)
    diffusion_rows = upstream_metrics.diffusion_cosine_rows(
        (states[0],),
        (states[1],),
        structured_sequence,
        native_sequence,
        motif_start,
        motif_end,
        distance_bins=[0, 8, 32, 128, 512, 1024, 2048, 4096, 10240],
        far_field_threshold=1024,
        relative_distal_threshold=0.75,
        relative_distal_thresholds=[0.25, 0.50, 0.75],
        max_positions_per_bin=1024,
        motif_anisotropy_baselines=structured_baselines,
        control_anisotropy_baselines=native_baselines,
        seed=_stable_seed(structured["job_id"], native["job_id"], "diffusion"),
    )
    diffusion_raw = next(row for row in diffusion_rows if str(row["metric_variant"]) == "raw")
    return {
        "pair_group_id": str(structured["pair_group_id"]),
        "seed": int(structured["seed"]),
        "length": int(structured["length"]),
        "length_group": int(structured["length_group"]),
        "delta_cs": structured_separation - native_separation,
        "c_cross": structured_cross,
        "d_distal": float(diffusion_raw["relative_distal_075"]),
        "d_distal_025": float(diffusion_raw["relative_distal_025"]),
        "d_distal_050": float(diffusion_raw["relative_distal_050"]),
        "structured_context_separation": structured_separation,
        "native_context_separation": native_separation,
        "metric_source": "pinned_upstream_metrics.py",
        "representation": representation,
    }


def extract_long_context_shard(
    suite: Suite,
    *,
    model: ModelProtocol,
    shard_index: int,
    pair_manifest: str | Path,
    output_root: str | Path,
    encoder: NucleotideEncoder | None = None,
    device: str | None = None,
    expected_pair_sha256: str | None = None,
) -> Path:
    """Evaluate one deterministic shard of native-capability transcript pairs with the entry's encoder."""

    actual_pair_sha256 = sha256_file(pair_manifest)
    if expected_pair_sha256 is not None and actual_pair_sha256 != expected_pair_sha256:
        raise ValueError(f"pair manifest SHA-256 mismatch: {actual_pair_sha256} != {expected_pair_sha256}")
    records = load_pair_manifest(pair_manifest)
    groups = group_pair_records(records)
    group_ids = list(groups)
    bounds = shard_bounds(len(group_ids), suite.long_context_shards_per_model, shard_index)
    selected_ids = group_ids[bounds.start : bounds.stop]
    maximum = max(int(record["length"]) for group_id in selected_ids for record in groups[group_id])
    if maximum > model.nucleotide_limit:
        raise ValueError(f"native long-context shard requests {maximum} nt, above {model.nucleotide_limit}")
    owned_encoder = encoder is None
    if encoder is None:
        from riboloop_bench.rnatype.model import load_encoder

        encoder = load_encoder(model, device=device)
    metrics = load_upstream_metrics(suite.protocol.checkout)
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    try:
        for group_id in selected_ids:
            group = groups[group_id]
            structured = next(item for item in group if item["control_type"] == "structured")
            native = next(item for item in group if item["control_type"] == "native")
            rows.append(
                {
                    "model": model.alias,
                    "revision": model.revision,
                    "inference_k": model.k,
                    **evaluate_pair(
                        encoder=encoder,
                        structured=structured,
                        native=native,
                        upstream_metrics=metrics,
                        representation=f"final_k{model.k}" if model.k else "final",
                    ),
                }
            )
    finally:
        if owned_encoder:
            encoder.close()
    destination = Path(output_root) / "long_context" / model.alias / "shards"
    destination /= f"{shard_name(shard_index, suite.long_context_shards_per_model)}.jsonl"
    write_jsonl(destination, rows)
    metadata = {
        "state": "complete",
        "task": "long_context_native_capability",
        "suite_sha256": suite.fingerprint,
        "protocol_sha256": suite.protocol.fingerprint,
        "upstream_commit": suite.protocol.upstream_commit,
        "model_alias": model.alias,
        "model_revision": model.revision,
        "inference_k": model.k,
        "pair_manifest_sha256": actual_pair_sha256,
        "shard_index": shard_index,
        "shard_count": suite.long_context_shards_per_model,
        "group_start": bounds.start,
        "group_stop": bounds.stop,
        "pair_groups": selected_ids,
        "rows": len(rows),
        "elapsed_seconds": time.monotonic() - started,
        "data_file": destination.name,
    }
    write_json_atomic(destination.with_suffix(".json"), metadata)
    return destination


def _bootstrap_mean(values: NDArray[np.float64], *, seed: int, replicates: int = 2000) -> tuple[float, float, float]:
    if values.ndim != 1 or values.size == 0:
        raise ValueError("bootstrap values must be a non-empty vector")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    samples = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    )


def merge_long_context_model(
    suite: Suite,
    *,
    model: ModelProtocol,
    pair_manifest: str | Path,
    output_root: str | Path,
    expected_pair_sha256: str | None = None,
) -> dict[str, Any]:
    """Merge all pair shards and summarize endpoints by capability length."""

    actual_pair_sha256 = sha256_file(pair_manifest)
    if expected_pair_sha256 is not None and actual_pair_sha256 != expected_pair_sha256:
        raise ValueError("pair manifest changed before long-context aggregation")
    groups = group_pair_records(load_pair_manifest(pair_manifest))
    expected_ids = set(groups)
    root = Path(output_root) / "long_context" / model.alias
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in range(suite.long_context_shards_per_model):
        path = root / "shards" / f"{shard_name(index, suite.long_context_shards_per_model)}.jsonl"
        meta_path = path.with_suffix(".json")
        if not path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        for key, expected in {
            "state": "complete",
            "suite_sha256": suite.fingerprint,
            "protocol_sha256": suite.protocol.fingerprint,
            "upstream_commit": suite.protocol.upstream_commit,
            "model_alias": model.alias,
            "model_revision": model.revision,
            "inference_k": model.k,
            "pair_manifest_sha256": actual_pair_sha256,
        }.items():
            if metadata.get(key) != expected:
                raise ValueError(f"stale long-context shard {index}: {key}")
        for row in read_jsonl(path):
            group_id = str(row["pair_group_id"])
            if group_id in seen:
                raise ValueError(f"duplicate pair group in long-context shards: {group_id}")
            seen.add(group_id)
            rows.append(row)
    if seen != expected_ids:
        raise ValueError(f"long-context shard coverage mismatch: missing={sorted(expected_ids - seen)[:10]}")
    rows.sort(
        key=lambda row: (
            int(row["length_group"]),
            int(row["seed"]),
            str(row["pair_group_id"]),
        )
    )
    write_jsonl(root / "pair_metrics.jsonl", rows)
    summaries: list[dict[str, Any]] = []
    for length in sorted({int(row["length_group"]) for row in rows}):
        group = [row for row in rows if int(row["length_group"]) == length]
        result: dict[str, Any] = {
            "length": length,
            "actual_length_min": min(int(row["length"]) for row in group),
            "actual_length_max": max(int(row["length"]) for row in group),
            "n_pairs": len(group),
        }
        for offset, metric in enumerate(("delta_cs", "c_cross", "d_distal")):
            values = np.asarray([float(row[metric]) for row in group], dtype=np.float64)
            mean, low, high = _bootstrap_mean(values, seed=42 + offset + length)
            result[metric] = mean
            result[f"{metric}_ci_low"] = low
            result[f"{metric}_ci_high"] = high
        summaries.append(result)
    document = {
        "model": model.alias,
        "revision": model.revision,
        "inference_k": model.k,
        "status": "native_capability_only",
        "paper_table_eligible": False,
        "paper_table_reason": str(suite.protocol.long_context["unsupported_reason"]),
        "upstream_commit": suite.protocol.upstream_commit,
        "pair_manifest_sha256": actual_pair_sha256,
        "suite_sha256": suite.fingerprint,
        "lengths": summaries,
    }
    write_json_atomic(root / "summary.json", document)
    return document
