"""Adapter family registry.

A registry entry's ``family`` selects the loader. Keeping the mapping explicit means an
unknown family fails at configuration load rather than at the first forward pass, several
GPU-hours into a campaign.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from riboloop_bench.models.autoregressive import CausalMeanLogLikAdapter, Evo2Adapter
from riboloop_bench.models.base import AdapterError, ModelAdapter
from riboloop_bench.models.fairseq_rna import FairseqRNAAdapter
from riboloop_bench.models.masked_lm import MaskedLanguageModelAdapter
from riboloop_bench.models.paddle_rnaernie import PaddleRNAErnieAdapter
from riboloop_bench.models.rnafm import RNAFMAdapter
from riboloop_bench.models.spec import (
    AUTOREGRESSIVE,
    MASKED_MARGINALS,
    MASKED_MARGINALS_VARIANT,
    WT_MARGINALS,
    ModelSpec,
)
from riboloop_bench.models.vendored import AidoRnaBertAdapter, RiboSpanAdapter, RiNALMoAdapter

Builder = Callable[..., ModelAdapter]

BIDIRECTIONAL = frozenset({MASKED_MARGINALS, WT_MARGINALS})
"""A bidirectional encoder can serve either whole-sequence estimator; the entry chooses."""

BIDIRECTIONAL_PER_SITE = BIDIRECTIONAL | frozenset({MASKED_MARGINALS_VARIANT})
"""Also serves the per-position estimator through ``masked_site_log_probs_batch``."""

FAMILIES: dict[str, tuple[Builder, frozenset[str]]] = {
    "masked_lm": (MaskedLanguageModelAdapter.from_spec, BIDIRECTIONAL_PER_SITE),
    "rnafm_native": (RNAFMAdapter.from_spec, BIDIRECTIONAL_PER_SITE),
    "causal_lm": (CausalMeanLogLikAdapter.from_spec, frozenset({AUTOREGRESSIVE})),
    "evo2": (Evo2Adapter.from_spec, frozenset({AUTOREGRESSIVE})),
    "ribospan": (RiboSpanAdapter.from_spec, BIDIRECTIONAL_PER_SITE),
    "rnabert": (AidoRnaBertAdapter.from_spec, BIDIRECTIONAL_PER_SITE),
    "rinalmo": (RiNALMoAdapter.from_spec, BIDIRECTIONAL_PER_SITE),
    "ernierna": (FairseqRNAAdapter.from_spec, frozenset({MASKED_MARGINALS_VARIANT})),
    "hydrarna": (FairseqRNAAdapter.from_spec, frozenset({MASKED_MARGINALS_VARIANT})),
    "rnaernie_native": (PaddleRNAErnieAdapter.from_spec, frozenset({MASKED_MARGINALS_VARIANT})),
}
"""Family name to (loader, the scoring modes that family can serve)."""


def build_adapter(spec: ModelSpec, *, device: str | None = None) -> ModelAdapter:
    """Build the adapter for one registry entry.

    Raises:
        AdapterError: On an unknown family or a family whose scoring mode disagrees with
            the entry's declared mode.
    """
    if spec.family not in FAMILIES:
        raise AdapterError(f"{spec.alias}: unknown adapter family {spec.family!r}; known families: {sorted(FAMILIES)}")
    builder, supported = FAMILIES[spec.family]
    if spec.scoring_mode not in supported:
        raise AdapterError(
            f"{spec.alias}: family {spec.family!r} serves {sorted(supported)} "
            f"but the entry declares {spec.scoring_mode!r}"
        )
    return builder(spec, device=device)


def describe_families() -> dict[str, Any]:
    """Return the family-to-scoring-mode map for provenance and documentation."""
    return {name: sorted(modes) for name, (_, modes) in sorted(FAMILIES.items())}
