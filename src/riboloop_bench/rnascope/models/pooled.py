"""Sequence-level cached embeddings for the unchanged RNA-Scope trainers."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn


class PooledAdapter(nn.Module):
    """Map a task's source sequences to frozen pooled vectors, represented as one token.

    All selected heads use masked mean before their MLP. A one-token representation
    therefore preserves their input and gradients. This adapter is not for per-base
    labels, CNNs or ResNets.
    """

    vectors: Tensor

    def __init__(self, sequences: Sequence[str], vectors: Tensor, maximum: int):
        super().__init__()
        if vectors.ndim != 2 or len(vectors) != len(sequences) or not torch.isfinite(vectors).all():
            raise ValueError("Invalid pooled feature matrix")
        self.hidden_size = vectors.shape[1]
        self.max_nucleotide_length = maximum
        self.index: dict[str, int] = {}
        for i, sequence in enumerate(sequences):
            previous = self.index.get(sequence)
            if previous is not None and not torch.equal(vectors[previous], vectors[i]):
                raise ValueError("Duplicate sequence has inconsistent cached features")
            self.index.setdefault(sequence, i)
        self.register_buffer("vectors", vectors, persistent=False)

    def tokenize_batch(self, sequences: Sequence[str], max_length: int) -> tuple[Tensor, Tensor]:
        if max_length > self.max_nucleotide_length:
            raise ValueError("Trainer requested a longer context than the cache")
        keys = [sequence.upper().replace("T", "U")[:max_length] for sequence in sequences]
        ids = torch.tensor([[self.index[key]] for key in keys], dtype=torch.long)
        return ids, torch.ones_like(ids)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        return self.vectors[input_ids[:, 0]].unsqueeze(1)
