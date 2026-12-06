"""Exact shard coverage and stale-input rejection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from riboloop_bench.common.sharding import shard_bounds
from riboloop_bench.rnatype.sharding import merge_embedding_shards, write_embedding_shard, write_npy_atomic


def test_write_and_merge_exact_shards(tmp_path: Path) -> None:
    for index in range(3):
        bounds = shard_bounds(10, 3, index)
        indices = np.arange(bounds.start, bounds.stop)
        vectors = np.stack([indices, indices + 100], axis=1).astype(np.float32)
        write_embedding_shard(
            tmp_path,
            bounds=bounds,
            global_indices=indices,
            embeddings=vectors,
            metadata={"fingerprint": "same"},
        )
    merged, metadata = merge_embedding_shards(
        tmp_path,
        shard_count=3,
        expected_rows=10,
        required_metadata={"fingerprint": "same"},
    )
    assert merged.shape == (10, 2)
    np.testing.assert_array_equal(merged[:, 0], np.arange(10))
    assert len(metadata) == 3
    assert sorted(path.name for path in tmp_path.iterdir())[:2] == ["shard-00-of-03.json", "shard-00-of-03.npz"]
    np.testing.assert_array_equal(np.load(write_npy_atomic(tmp_path / "merged.npy", merged)), merged)


def test_merge_rejects_stale_metadata(tmp_path: Path) -> None:
    bounds = shard_bounds(2, 1, 0)
    write_embedding_shard(
        tmp_path,
        bounds=bounds,
        global_indices=np.arange(2),
        embeddings=np.zeros((2, 3), dtype=np.float32),
        metadata={"fingerprint": "old"},
    )
    with pytest.raises(ValueError, match="stale shard metadata"):
        merge_embedding_shards(
            tmp_path,
            shard_count=1,
            expected_rows=2,
            required_metadata={"fingerprint": "new"},
        )
