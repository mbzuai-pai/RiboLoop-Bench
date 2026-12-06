"""RNA-Type shard extraction and exact-order merge."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from riboloop_bench.rnatype.config import ModelProtocol, load_suite
from riboloop_bench.rnatype.rna_type import extract_rna_type_shard, merge_rna_type_model


class FakeEncoder:
    def __init__(self, protocol: ModelProtocol) -> None:
        self.protocol = protocol
        self.closed = False

    def mean_pool_batch(self, sequences: Sequence[str]) -> np.ndarray:
        rows = np.zeros((len(sequences), self.protocol.hidden_size), dtype=np.float32)
        for index, sequence in enumerate(sequences):
            rows[index, 0] = len(sequence)
            rows[index, 1] = sum(ord(base) for base in sequence) % 997
        return rows

    def close(self) -> None:
        self.closed = True


@pytest.mark.upstream
def test_smoke_shard_extracts_and_merges_in_released_order(
    repo_root: Path, ribospan_root: Path, tmp_path: Path
) -> None:
    suite = load_suite(repo_root / "configs/rnatype/suites/smoke.yaml")
    model = suite.protocol.model("Riboloop-10M-Base")
    dataset = ribospan_root / suite.protocol.data["rna_type_sequences"].relative_path
    extract_rna_type_shard(
        suite,
        model=model,
        shard_index=0,
        dataset_path=dataset,
        output_root=tmp_path,
        encoder=FakeEncoder(model),  # type: ignore[arg-type]
    )
    embeddings, records = merge_rna_type_model(
        suite,
        model=model,
        dataset_path=dataset,
        output_root=tmp_path,
    )
    assert embeddings.shape == (32, 640)
    assert [int(value) for value in embeddings[:, 0]] == [min(len(record.sequence), 1022) for record in records]
