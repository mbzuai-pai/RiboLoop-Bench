"""Per-nucleotide final hidden states: the interface every frozen-representation benchmark uses.

Each embedding-capable adapter implements ``nucleotide_states(sequences)``. A new model family
only has to provide that method (see ``docs/user/models.md``); every benchmark that pools,
caches or probes embeddings then works for it unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch

from riboloop_bench.models.base import AdapterError

PRECISIONS = ("bfloat16", "float32")


@torch.inference_mode()
def nucleotide_states(adapter: Any, sequences: Sequence[str], *, precision: str = "bfloat16") -> list[torch.Tensor]:
    """Final-layer state of each nucleotide, boundary and padding tokens removed, as CPU float32 tensors.

    ``precision`` is the compute precision on CUDA: ``bfloat16`` autocast (the default) or plain ``float32``.
    RNAErnie's Paddle model always computes in float32 and the Fairseq models only in bfloat16.

    Raises:
        AdapterError: When the adapter's family serves no embeddings (for example a causal LM), or when it does not
            return one finite state per nucleotide.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    method = getattr(adapter, "nucleotide_states", None)
    if method is None:
        raise AdapterError(f"{adapter.spec.alias}: family {adapter.spec.family!r} provides no nucleotide states")
    batch = list(sequences)
    states = cast(list[torch.Tensor], list(method(batch, precision=precision)))
    lengths = [len(sequence) for sequence in batch]
    if [len(state) for state in states] != lengths or not all(bool(torch.isfinite(state).all()) for state in states):
        raise AdapterError(f"{adapter.spec.alias}: invalid nucleotide states (one finite state per nucleotide)")
    return states
