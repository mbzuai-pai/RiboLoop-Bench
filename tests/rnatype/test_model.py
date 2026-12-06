"""The RNA-Type encoder over the shared model layer, and length batching."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from riboloop_bench.models.cards import ModelCard
from riboloop_bench.rnatype.config import ModelProtocol
from riboloop_bench.rnatype.model import AdapterEncoder, plan_length_batches


class FakeAdapter:
    def __init__(self, hidden_size: int = 8) -> None:
        self.hidden_size = hidden_size
        self.seen: list[str] = []

    def nucleotide_states(self, sequences: Sequence[str], *, precision: str = "bfloat16") -> list[torch.Tensor]:
        self.seen.extend(sequences)
        return [torch.ones(len(sequence), self.hidden_size) for sequence in sequences]


def protocol(hidden_size: int = 8) -> ModelProtocol:
    card = ModelCard(alias="Test", family="masked_lm", source="test", nucleotide_limit=1022, inference_k=12)
    return ModelProtocol("Riboloop-Test-Base", card, hidden_size)


def test_encoder_normalizes_and_pools_in_float32() -> None:
    adapter = FakeAdapter()
    encoder = AdapterEncoder(adapter, protocol())
    states = encoder.encode_batch(["acgu", "A"])
    assert [tuple(value.shape) for value in states] == [(4, 8), (1, 8)]
    assert adapter.seen == ["ACGT", "A"]
    pooled = encoder.mean_pool_batch(["ACGU"])
    assert pooled.shape == (1, 8)
    assert pooled.dtype == np.float32


def test_encoder_rejects_beyond_native_limit_and_wrong_width() -> None:
    with pytest.raises(ValueError, match="exceeds native limit"):
        AdapterEncoder(FakeAdapter(), protocol()).encode_batch(["A" * 1023])
    with pytest.raises(RuntimeError, match="hidden size"):
        AdapterEncoder(FakeAdapter(hidden_size=4), protocol()).encode_batch(["ACGU"])


def test_length_batch_plan_preserves_indices_and_budget() -> None:
    sequences = ["A" * 10, "A" * 3, "A" * 8, "A"]
    plans = plan_length_batches(sequences, token_budget=20, max_batch_size=3)
    observed = [index for plan in plans for index in plan.indices]
    assert sorted(observed) == list(range(len(sequences)))
    for plan in plans:
        encoded_max = max(len(sequences[index]) + 2 for index in plan.indices)
        assert encoded_max * len(plan.indices) <= 20
