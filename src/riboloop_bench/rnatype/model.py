"""The frozen RNA-Type encoder: any carded model through the shared model layer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from riboloop_bench.rnatype.config import ModelProtocol
from riboloop_bench.rnatype.data import normalize_sequence


@dataclass(frozen=True)
class BatchPlan:
    """One length-aware batch in local record-index space."""

    indices: tuple[int, ...]
    max_nucleotides: int


def plan_length_batches(sequences: Sequence[str], *, token_budget: int, max_batch_size: int) -> list[BatchPlan]:
    """Pack sequences by length while preserving explicit output indices."""

    if token_budget < 1 or max_batch_size < 1:
        raise ValueError("token_budget and max_batch_size must be positive")
    order = sorted(range(len(sequences)), key=lambda index: (len(sequences[index]), index))
    batches: list[BatchPlan] = []
    current: list[int] = []
    current_max = 0
    for index in order:
        length = len(sequences[index]) + 2
        candidate_max = max(current_max, length)
        candidate_size = len(current) + 1
        if current and (candidate_size > max_batch_size or candidate_max * candidate_size > token_budget):
            batches.append(BatchPlan(indices=tuple(current), max_nucleotides=current_max - 2))
            current = []
            current_max = 0
        current.append(index)
        current_max = max(current_max, length)
        if current_max > token_budget:
            raise ValueError(f"one encoded sequence of length {current_max} exceeds token budget {token_budget}")
    if current:
        batches.append(BatchPlan(indices=tuple(current), max_nucleotides=current_max - 2))
    return batches


class NucleotideEncoder(Protocol):
    """What RNA-Type needs from a frozen model."""

    protocol: ModelProtocol

    def encode_batch(self, sequences: Sequence[str]) -> list[Tensor]:
        """Return one [nucleotides, hidden] tensor per sequence."""
        ...

    def mean_pool_batch(self, sequences: Sequence[str]) -> NDArray[np.float32]:
        """Return one mean-pooled vector per sequence."""
        ...

    def safe_metadata(self) -> dict[str, object]:
        """Provenance without paths, hosts or credentials."""
        ...

    def close(self) -> None:
        """Release model memory."""
        ...


class AdapterEncoder:
    """Any carded model (``configs/models.yaml``) behind the RNA-Type encoder interface."""

    def __init__(self, adapter: Any, protocol: ModelProtocol) -> None:
        self.adapter = adapter
        self.protocol = protocol

    @classmethod
    def from_card(cls, protocol: ModelProtocol, *, device: str | None = None) -> AdapterEncoder:
        """Load the protocol entry's card, at its operating point, through the shared model layer."""
        from riboloop_bench.models import load_model

        return cls(load_model(protocol.card, device=device), protocol)

    @torch.inference_mode()
    def encode_batch(self, sequences: Sequence[str]) -> list[Tensor]:
        """Return final nucleotide states as CPU FP32 tensors."""
        from riboloop_bench.models import nucleotide_states

        normalized = [normalize_sequence(sequence) for sequence in sequences]
        if any(len(sequence) > self.protocol.nucleotide_limit for sequence in normalized):
            raise ValueError(f"{self.protocol.alias}: input exceeds native limit {self.protocol.nucleotide_limit}")
        states = nucleotide_states(self.adapter, normalized) if normalized else []
        if any(int(state.shape[1]) != self.protocol.hidden_size for state in states):
            raise RuntimeError(
                f"{self.protocol.alias}: hidden size does not match protocol {self.protocol.hidden_size}"
            )
        return states

    def mean_pool_batch(self, sequences: Sequence[str]) -> NDArray[np.float32]:
        """Return final nucleotide-only mean-pooled vectors in FP32."""
        states = self.encode_batch(sequences)
        if not states:
            return np.empty((0, self.protocol.hidden_size), dtype=np.float32)
        return np.stack([state.mean(dim=0).numpy() for state in states]).astype(np.float32, copy=False)

    def close(self) -> None:
        self.adapter.close()

    def safe_metadata(self) -> dict[str, object]:
        return {
            **self.adapter.safe_metadata(),
            "adapter": "AdapterEncoder",
            "card": self.protocol.card.alias,
            "model_alias": self.protocol.alias,
            "hidden_size": self.protocol.hidden_size,
            "nucleotide_limit": self.protocol.nucleotide_limit,
        }


def load_encoder(model: ModelProtocol, *, device: str | None = None) -> NucleotideEncoder:
    """The entry's card at its operating point, through the shared model layer."""
    return AdapterEncoder.from_card(model, device=device)
