"""Frozen mean-pooled embeddings for every benchmark sequence, for any carded model.

Sequences longer than a model's context are split into equal windows whose nucleotide states are
concatenated before pooling, so every model sees every nucleotide (no truncation).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def windows(sequence: str, limit: int) -> list[str]:
    count = math.ceil(len(sequence) / limit)
    size = math.ceil(len(sequence) / count)
    return [sequence[i : i + size] for i in range(0, len(sequence), size)]


def extract(
    sequences_path: Path,
    output: Path,
    adapter: Any,
    *,
    limit: int,
    families: list[str] | None = None,
    batch_size: int = 64,
    max_tokens: int = 32768,
    layers: bool = False,
    segments: int = 0,
) -> None:
    """Write `ids` (species_id|family) and FP16 `pooled` to `output`.

    `layers` adds per-block means for RiboLoop. `segments` adds `segments` (n, S, d): means over S equal
    relative-position bins, an alignment-free positional readout. A sequence split into m windows gets S/m
    bins per window, which equals global binning up to rounding because windows are equal-sized.
    """
    import torch

    from riboloop_bench.models.embeddings import nucleotide_states
    from riboloop_bench.models.riboloop import capture_blocks

    frame = pd.read_csv(sequences_path, sep="\t", keep_default_na=False)
    if families:
        frame = frame[frame.family.isin(families)].reset_index(drop=True)
    ids = (frame.species_id + "|" + frame.family).to_numpy(dtype=str)
    unique = sorted(set(frame.sequence), key=len)
    pieces = {s: windows(s, limit) for s in unique}
    chunks = sorted({w for parts in pieces.values() for w in parts}, key=len)
    bins: dict[str, set[int]] = defaultdict(set)
    if segments:
        for parts in pieces.values():
            if segments % len(parts):
                raise ValueError(f"{segments} segments cannot be split over {len(parts)} windows")
            for part in parts:
                bins[part].add(segments // len(parts))
    segment_sums: dict[tuple[str, int], tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}
    captures: list[Any] = []
    hooks = capture_blocks(adapter, captures) if layers else []
    sums: dict[str, np.ndarray[Any, Any]] = {}
    layer_sums: dict[str, np.ndarray[Any, Any]] = {}
    begin = time.perf_counter()
    by_length: dict[int, list[str]] = defaultdict(list)
    for chunk in chunks:
        by_length[len(chunk)].append(chunk)
    done = 0
    try:
        for length, texts in sorted(by_length.items()):
            size = max(1, min(batch_size, max_tokens // (length + 2)))
            for start in range(0, len(texts), size):
                batch = texts[start : start + size]
                captures.clear()
                states = nucleotide_states(adapter, batch)
                for i, (text, state) in enumerate(zip(batch, states, strict=True)):
                    sums[text] = state.float().sum(0).numpy()
                    for count in bins.get(text, ()):
                        split = torch.tensor_split(state.float(), count)
                        segment_sums[(text, count)] = (
                            np.stack([piece.sum(0).numpy() for piece in split]),
                            np.array([len(piece) for piece in split], dtype=np.float64),
                        )
                    if layers:
                        layer_sums[text] = np.stack([h[i, 1 : length + 1].float().sum(0).numpy() for h in captures])
                done += len(batch)
            print(f"length {length}: {done}/{len(chunks)} chunks, {time.perf_counter() - begin:.0f}s", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        adapter.close()
    pooled = {s: sum(sums[w] for w in pieces[s]) / len(s) for s in unique}
    arrays: dict[str, Any] = dict(ids=ids, pooled=np.stack([pooled[s] for s in frame.sequence]).astype(np.float16))
    if layers:
        means = {s: sum(layer_sums[w] for w in pieces[s]) / len(s) for s in unique}
        arrays["layers"] = np.stack([means[s] for s in frame.sequence], axis=1).astype(np.float16)
    if segments:
        by_sequence = {}
        for s in unique:
            count = segments // len(pieces[s])
            total = np.concatenate([segment_sums[(w, count)][0] for w in pieces[s]])
            sizes = np.concatenate([segment_sums[(w, count)][1] for w in pieces[s]])
            by_sequence[s] = total / np.maximum(sizes, 1)[:, None]
        arrays["segments"] = np.stack([by_sequence[s] for s in frame.sequence]).astype(np.float16)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    print(f"{output.name}: {len(ids)} sequences, {len(unique)} unique, {time.perf_counter() - begin:.0f}s", flush=True)
