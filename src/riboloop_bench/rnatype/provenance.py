"""Audit of the pinned RIBOSPAN-FM checkout: its commit and the size and SHA-256 of each released table."""

from __future__ import annotations

from riboloop_bench.common.provenance import UpstreamAudit, audit_checkout
from riboloop_bench.rnatype.config import Protocol


def audit_upstream(protocol: Protocol, *, include_rfam: bool = False) -> UpstreamAudit:
    """Audit the pinned checkout and its immutable benchmark data.

    The checkout holds only a Git LFS pointer for the Rfam annotations. Set ``include_rfam=True`` only when
    the real object has been materialised in place; normally it is verified at its own destination.
    """
    names = ["rna_type_sequences", "long_context_mrna"]
    if include_rfam:
        names.append("rfam_annotations")
    identities = {name: protocol.data[name] for name in names}
    return audit_checkout(protocol.checkout, protocol.upstream_commit, identities, lfs_record=True)
