"""Embedding shards: atomic writes with completion metadata, and exact-coverage merging."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any

import numpy as np
from numpy.typing import NDArray

from riboloop_bench.common.io import write_atomic, write_json_atomic
from riboloop_bench.common.sharding import ShardBounds


def _save_atomic(path: Path, save: Callable[[IO[bytes]], None]) -> Path:
    def write(temporary: Path) -> None:
        with temporary.open("wb") as handle:
            save(handle)

    return write_atomic(path, write)


def shard_name(index: int, count: int) -> str:
    """``shard-<index>-of-<count>``, both zero-padded to two digits."""
    return f"shard-{index:02d}-of-{count:02d}"


def write_embedding_shard(
    directory: str | Path,
    *,
    bounds: ShardBounds,
    global_indices: NDArray[Any],
    embeddings: NDArray[Any],
    metadata: Mapping[str, Any],
) -> Path:
    """Write one embedding shard and its completion metadata atomically."""
    indices = np.asarray(global_indices, dtype=np.int64)
    vectors = np.asarray(embeddings, dtype=np.float32)
    if not np.array_equal(indices, np.arange(bounds.start, bounds.stop, dtype=np.int64)):
        raise ValueError("shard indices do not match the declared contiguous bounds")
    if vectors.ndim != 2 or vectors.shape[0] != bounds.size:
        raise ValueError("embedding shard has an invalid shape")
    data_path = Path(directory) / f"{shard_name(bounds.index, bounds.count)}.npz"
    _save_atomic(data_path, lambda handle: np.savez(handle, indices=indices, embeddings=vectors))
    complete = {
        **dict(metadata),
        "shard_index": bounds.index,
        "shard_count": bounds.count,
        "start": bounds.start,
        "stop": bounds.stop,
        "rows": bounds.size,
        "embedding_dim": int(vectors.shape[1]),
        "data_file": data_path.name,
        "state": "complete",
    }
    write_json_atomic(data_path.with_suffix(".json"), complete)
    return data_path


def merge_embedding_shards(
    directory: str | Path,
    *,
    shard_count: int,
    expected_rows: int,
    required_metadata: Mapping[str, Any],
) -> tuple[NDArray[np.float32], list[dict[str, Any]]]:
    """Merge exact-coverage shards and reject stale or overlapping inputs."""
    root = Path(directory)
    merged: NDArray[np.float32] | None = None
    seen = np.zeros(expected_rows, dtype=np.int8)
    metadata_rows: list[dict[str, Any]] = []
    for shard_index in range(shard_count):
        path = root / f"{shard_name(shard_index, shard_count)}.npz"
        meta_path = path.with_suffix(".json")
        if not path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"missing shard {shard_index}: {path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("state") != "complete":
            raise ValueError(f"shard {shard_index} is not complete")
        for key, expected in required_metadata.items():
            if meta.get(key) != expected:
                raise ValueError(f"stale shard metadata {shard_index}: {key}={meta.get(key)!r} != {expected!r}")
        with np.load(path) as payload:
            indices = np.asarray(payload["indices"], dtype=np.int64)
            vectors = np.asarray(payload["embeddings"], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(indices):
            raise ValueError(f"invalid shard arrays: {path}")
        if np.any(indices < 0) or np.any(indices >= expected_rows):
            raise ValueError(f"out-of-range indices in {path}")
        if np.any(seen[indices]):
            raise ValueError(f"duplicate or overlapping indices in {path}")
        if merged is None:
            merged = np.empty((expected_rows, vectors.shape[1]), dtype=np.float32)
        elif vectors.shape[1] != merged.shape[1]:
            raise ValueError("embedding dimensions differ across shards")
        merged[indices] = vectors
        seen[indices] = 1
        metadata_rows.append(meta)
    if merged is None or not np.all(seen == 1):
        missing = np.flatnonzero(seen == 0)[:20].tolist()
        raise ValueError(f"shards do not exactly cover all rows; missing={missing}")
    return merged, metadata_rows


def write_npy_atomic(path: str | Path, array: NDArray[Any]) -> Path:
    """Write one NumPy array atomically."""
    return _save_atomic(Path(path), lambda handle: np.save(handle, np.asarray(array)))
