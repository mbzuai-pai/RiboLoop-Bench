"""Measure scoring throughput across batch sizes and recommend one per model.

Batch size changes how fast a model is scored, not what it scores: masked marginals are
computed per variant independently, padding is masked out of attention, and the
autoregressive path groups variants by exact length so no padding enters a per-token mean.
Batch size is therefore a host-specific throughput knob rather than part of the
comparability contract, which is why the recommendation is written to a separate tuning
file (``run --batch-sizes``) instead of into the fingerprinted model registry.

Throughput depends on sequence length as well as batch size, and the memory ceiling is set
by the longest window a model will actually see. The sweep therefore measures at several
representative lengths and recommends the largest batch size that both survives the longest
length and maximises throughput at the median one.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

from riboloop_bench.common.io import write_json_atomic
from riboloop_bench.models import build_adapter
from riboloop_bench.models.spec import ModelSpec
from riboloop_bench.rnagym.assays import AssayReference, load_reference_sheet
from riboloop_bench.rnagym.config import load_models, load_protocol
from riboloop_bench.rnagym.scoring import AUTOREGRESSIVE, SiteRequest, VariantJob

BASES = "ACGU"


def synthetic_sequence(length: int) -> str:
    """Return a deterministic nucleotide sequence of the requested length."""
    return (BASES * (length // len(BASES) + 1))[:length]


def window_lengths(references: Sequence[AssayReference]) -> dict[str, int]:
    """Return the short, median, and long window lengths actually present in the benchmark."""
    lengths = sorted(reference.length for reference in references)
    return {
        "short": lengths[len(lengths) // 10],
        "median": lengths[len(lengths) // 2],
        "long": lengths[-1],
    }


def masked_jobs(batch: int, length: int) -> list[VariantJob]:
    """Build one batch of single-site masked jobs at a fixed window length."""
    window = synthetic_sequence(length)
    position = length // 2
    return [
        VariantJob(
            row_index=index,
            window=window,
            sites=(SiteRequest(window_position=position, wild_type=window[position], mutant="G"),),
            window_start=0,
            windowed=False,
        )
        for index in range(batch)
    ]


def measure(adapter: Any, spec: ModelSpec, batch: int, length: int, *, repeats: int) -> dict[str, Any]:
    """Time one (batch, length) configuration and report throughput or the failure."""
    import torch

    payload_length = min(length, spec.nucleotide_limit)
    call: Callable[[], Any]
    try:
        if spec.scoring_mode == AUTOREGRESSIVE:
            work = [synthetic_sequence(payload_length).replace("U", "T")] * batch
            call = lambda: adapter.score_sequences(work)  # noqa: E731
        else:
            jobs = masked_jobs(batch, payload_length)
            call = lambda: adapter.score_masked_batch(jobs)  # noqa: E731

        call()  # warm up kernels and allocator before timing
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        for _ in range(repeats):
            call()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        return {
            "batch_size": batch,
            "length": payload_length,
            "ok": True,
            "variants_per_second": round(batch * repeats / elapsed, 2),
            "seconds_per_batch": round(elapsed / repeats, 4),
            "peak_bytes": peak,
            "peak_gib": round(peak / 1024**3, 2),
        }
    except Exception as error:  # noqa: BLE001 - an OOM is a result, not a crash
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "batch_size": batch,
            "length": payload_length,
            "ok": False,
            "error_type": type(error).__name__,
            "error": str(error)[:200],
        }


def recommend(results: list[dict[str, Any]], longest: int) -> dict[str, Any]:
    """Pick the batch size that is both safe at the longest window and fastest at the median.

    Safety comes first: a batch size that fails at the longest window would abort a unit
    partway through a campaign, which costs more than the throughput it buys.
    """
    safe = {row["batch_size"] for row in results if row["ok"] and row["length"] == longest}
    candidates = [row for row in results if row["ok"] and row["batch_size"] in safe and row["length"] != longest]
    if not candidates:
        candidates = [row for row in results if row["ok"] and row["batch_size"] in safe]
    if not candidates:
        return {"batch_size": 1, "basis": "no configuration succeeded; falling back to one"}
    best = max(candidates, key=lambda row: row["variants_per_second"])
    return {
        "batch_size": best["batch_size"],
        "variants_per_second": best["variants_per_second"],
        "measured_at_length": best["length"],
        "peak_gib_at_longest": next(
            (
                row["peak_gib"]
                for row in results
                if row["ok"] and row["batch_size"] == best["batch_size"] and row["length"] == longest
            ),
            None,
        ),
        "basis": "largest safe batch at the longest window, maximising throughput",
    }


def sweep(args: argparse.Namespace) -> int:
    """Sweep every requested model at the benchmark's window lengths and write the tuning report."""
    registry = load_models(args.registry)
    protocol = load_protocol(args.protocol)
    references = load_reference_sheet(
        protocol.reference_sheet_path(args.upstream), expected_rows=protocol.expected_assays
    )
    lengths = window_lengths(references)
    print(json.dumps({"benchmark_window_lengths": lengths}, sort_keys=True), flush=True)

    try:
        import torch

        total_memory = int(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else 0
    except ImportError:
        total_memory = 0
    ceiling = int(total_memory * args.memory_fraction) if total_memory else 0

    report: dict[str, Any] = {"window_lengths": lengths, "memory_ceiling_bytes": ceiling, "models": {}}
    for alias in args.models:
        spec = registry.get(alias)
        print(f"[sweep] {alias}", flush=True)
        try:
            adapter: Any = build_adapter(spec, device=args.device)
        except Exception as error:  # noqa: BLE001 - a model that cannot load is reported, not fatal
            report["models"][alias] = {"loaded": False, "error_type": type(error).__name__, "error": str(error)[:300]}
            print(f"[sweep] {alias}: cannot load ({type(error).__name__})", flush=True)
            continue

        results: list[dict[str, Any]] = []
        try:
            longest = min(lengths["long"], spec.nucleotide_limit)
            for label in ("long", "median", "short"):
                length = min(lengths[label], spec.nucleotide_limit)
                for batch in sorted(args.sizes):
                    row = measure(adapter, spec, batch, length, repeats=args.repeats)
                    results.append({**row, "label": label})
                    status = (
                        f"{row['variants_per_second']:>9.1f} var/s  peak {row['peak_gib']:>5.2f} GiB"
                        if row["ok"]
                        else f"FAILED {row['error_type']}"
                    )
                    print(f"  {label:6s} len={row['length']:>5d} bs={batch:>4d}  {status}", flush=True)
                    if not row["ok"]:
                        break
                    if ceiling and row["peak_bytes"] > ceiling:
                        print(f"  {label:6s} stopping: peak exceeded the memory ceiling", flush=True)
                        break
            report["models"][alias] = {
                "loaded": True,
                "declared_batch_size": spec.batch_size,
                "nucleotide_limit": spec.nucleotide_limit,
                "scoring_mode": spec.scoring_mode,
                "results": results,
                "recommendation": recommend(results, longest),
                "adapter": adapter.safe_metadata(),
            }
            print(f"[sweep] {alias}: recommend {report['models'][alias]['recommendation']}", flush=True)
        finally:
            adapter.close()

    write_json_atomic(args.output, report)
    print(json.dumps({"written": args.output.name, "models": sorted(report["models"])}, sort_keys=True))
    return 0
