"""Checksums, upstream audit, and runtime capture.

Provenance here is deliberately path-free. A record states what was verified and what the
runtime was, never where it lived, so generated evidence can be committed or published
without leaking server identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from riboloop_bench.common.provenance import ProvenanceError, UpstreamAudit, audit_checkout
from riboloop_bench.rnagym.config import Protocol


def audit_upstream(protocol: Protocol, upstream: str | Path | None = None) -> UpstreamAudit:
    """Verify the pinned RNAGym checkout and every input it ships.

    Inputs whose ``relative_path`` escapes the submodule are skipped here. The downloaded
    variant tables (``distribution`` in the protocol) are verified by ``prepare``.

    Args:
        protocol: The locked protocol.
        upstream: The RNAGym checkout. When ``None`` it is ``protocol.submodule_path``, located
            through :func:`riboloop_bench.common.paths.resolve_checkout`, which honours
            ``RIBOLOOP_BENCH_VENDOR``.
    """
    shipped = {
        name: identity
        for name, identity in sorted(protocol.data.items())
        if not identity.relative_path.startswith("..")
    }
    return audit_checkout(protocol.checkout(upstream), protocol.upstream_commit, shipped)


def environment_report() -> dict[str, Any]:
    """Capture the inference runtime without revealing host identity."""
    report: dict[str, Any] = {
        "torch_available": False,
        "torch_version": None,
        "cuda_version": None,
        "accelerator_available": False,
        "visible_accelerators": 0,
        "device_name": None,
        "compute_capability": None,
    }
    try:
        import torch
    except ImportError:
        return report

    report["torch_available"] = True
    report["torch_version"] = str(torch.__version__)
    report["cuda_version"] = None if torch.version.cuda is None else str(torch.version.cuda)
    available = bool(torch.cuda.is_available())
    report["accelerator_available"] = available
    if available:
        report["visible_accelerators"] = int(torch.cuda.device_count())
        report["device_name"] = str(torch.cuda.get_device_name(0))
        major, minor = torch.cuda.get_device_capability(0)
        report["compute_capability"] = f"{major}.{minor}"
    return report


def runtime_summary(*, require_single_gpu: bool) -> dict[str, Any]:
    """Return the runtime report, optionally requiring exactly one visible accelerator.

    A formal single-GPU campaign requires exactly one visible device so a unit cannot be
    silently split across devices or land on the wrong one.

    Raises:
        ProvenanceError: When an accelerator is required and the requirement is unmet.
    """
    report = environment_report()
    if not require_single_gpu:
        return report
    if not report["accelerator_available"]:
        raise ProvenanceError("a formal run requires a visible CUDA accelerator")
    if report["visible_accelerators"] != 1:
        raise ProvenanceError(
            f"a formal run requires exactly one visible accelerator, found {report['visible_accelerators']}"
        )
    return report


def summarize_audit(audit: UpstreamAudit, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Combine an upstream audit with the runtime report for a single summary record."""
    summary: dict[str, Any] = {"upstream": audit.to_dict(), "runtime": environment_report()}
    if extra:
        summary.update(dict(extra))
    return summary
