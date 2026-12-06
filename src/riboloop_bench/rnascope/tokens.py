"""Lossless per-nucleotide caches for the released CNN and ResNet heads."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import Tensor, nn

from riboloop_bench.models import ModelCard, load_model, nucleotide_states
from riboloop_bench.rnascope.tasks import CONTEXT, TASKS, sequence_text


def write_token_cache(
    adapter: Any,
    sequences: list[str],
    cache: Any,
    reference: Any,
    batch_size: int = 32,
    max_tokens: int = 16384,
) -> None:
    """Deduplicate, preserve FP32 states, and check their means against the MLP cache."""
    first: dict[str, int] = {}
    for i, sequence in enumerate(sequences):
        first.setdefault(sequence, i)
    unique = sorted(first, key=len)
    offsets = np.cumsum([0, *map(len, unique)], dtype=np.int64)
    if "sequence" not in cache:
        cache.create_dataset("sequence", data=unique, dtype=h5py.string_dtype())
        cache.create_dataset("offsets", data=offsets)
        cache.create_dataset("ready", shape=(len(unique),), dtype="?", fillvalue=False)
    elif cache["sequence"].asstr()[:].tolist() != unique:
        raise ValueError("Token cache source sequences differ")
    ready = cache["ready"][:]
    start = 0
    while start < len(unique):
        length = len(unique[start])
        size = min(batch_size, max_tokens // (length + 2))
        if size < 1:
            raise ValueError("Token budget cannot fit a sequence")
        end = start + 1
        while end < min(start + size, len(unique)) and len(unique[end]) == length:
            end += 1
        # Keep original equal-length batch boundaries even when resuming a partial cache.
        if not ready[start:end].all():
            states = nucleotide_states(adapter, unique[start:end])
            for sequence, state in zip(unique[start:end], states, strict=True):
                np.testing.assert_allclose(
                    state.float().mean(0).numpy(), reference[first[sequence]], rtol=1e-5, atol=1e-5
                )
            width = states[0].shape[1]
            if "states" not in cache:
                cache.create_dataset(
                    "states",
                    shape=(int(offsets[-1]), width),
                    dtype="f4",
                    chunks=(min(128, int(offsets[-1])), width),
                    compression="lzf",
                    shuffle=True,
                )
            cache["states"][int(offsets[start]) : int(offsets[end])] = torch.cat(states).numpy()
            cache["ready"][start:end] = True
            if start // size % 32 == 0:
                cache.file.flush()
                print(f"TOKEN_PROGRESS sequences={end}/{len(unique)}", flush=True)
        start = end
    cache.file.flush()
    if not cache["ready"][:].all():
        raise ValueError("Incomplete token cache")


class TokenCacheAdapter(nn.Module):
    """Read true nucleotide states; only the trainable head runs on the GPU."""

    device_anchor: Tensor
    resident_states: Tensor

    def __init__(self, path: Path, sequences: list[str], model: str, maximum: int, preload_bytes: int = 16 * 2**30):
        super().__init__()
        self.cache = h5py.File(path, "r")
        if self.cache.attrs["model"] != model or self.cache.attrs["max_length"] != maximum:
            raise ValueError("Token cache model or context differs")
        if not self.cache["ready"][:].all():
            raise ValueError("Token cache is incomplete")
        unique = self.cache["sequence"].asstr()[:].tolist()
        if set(unique) != set(sequences):
            raise ValueError("Token cache/source sequence alignment differs")
        self.index = {sequence: i for i, sequence in enumerate(unique)}
        self.lengths = [len(sequence) for sequence in unique]
        self.offsets = self.cache["offsets"][:]
        self.hidden_size = int(self.cache["states"].shape[1])
        self.max_nucleotide_length = maximum
        self.register_buffer("device_anchor", torch.empty(0), persistent=False)
        dataset = self.cache["states"]
        resident = torch.from_numpy(dataset[:]) if dataset.size * 4 <= preload_bytes else torch.empty(0)
        self.register_buffer("resident_states", resident, persistent=False)

    def tokenize_batch(self, sequences: list[str], max_length: int) -> tuple[Tensor, Tensor]:
        if max_length > self.max_nucleotide_length:
            raise ValueError("Requested context exceeds token cache")
        keys = [sequence.upper().replace("T", "U")[:max_length] for sequence in sequences]
        ids = torch.tensor([[self.index[key]] for key in keys], dtype=torch.long)
        lengths = torch.tensor([len(key) for key in keys])
        mask = (torch.arange(int(lengths.max()))[None, :] < lengths[:, None]).long()
        return ids, mask

    @torch.no_grad()
    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        ids = input_ids[:, 0].tolist()
        maximum = attention_mask.shape[1] if attention_mask is not None else max(self.lengths[i] for i in ids)
        if self.resident_states.numel():
            features = torch.zeros(len(ids), maximum, self.hidden_size, device=self.device_anchor.device)
            for row, index in enumerate(ids):
                start, end = self.offsets[index : index + 2]
                features[row, : self.lengths[index]] = self.resident_states[int(start) : int(end)]
            return features
        features = torch.zeros(len(ids), maximum, self.hidden_size, pin_memory=self.device_anchor.is_cuda)
        for row, index in enumerate(ids):
            start, end = self.offsets[index : index + 2]
            values = self.cache["states"][int(start) : int(end)]
            features[row, : len(values)] = torch.from_numpy(values)
        return features.to(self.device_anchor.device, non_blocking=True)

    def close(self) -> None:
        self.cache.close()


def build_token_cache(
    card: ModelCard,
    *,
    model_path: Path | None,
    data_root: Path,
    output: Path,
    pooled_reference: Path,
    task_index: int,
    max_length: int = CONTEXT,
) -> None:
    """Write one task's per-nucleotide states, each checked against the model's pooled cache."""
    max_length = min(max_length, card.nucleotide_limit)
    name, k = card.alias, card.inference_k
    relative = TASKS[task_index][0]
    rows = json.loads((data_root / relative).read_text())
    sequences = [sequence_text(row, max_length) for row in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(pooled_reference, "r") as source, h5py.File(output, "a") as cache:
        settings = {"model": name, "max_length": max_length, "k": k or 0, "task": relative}
        if len(cache.attrs) and any(cache.attrs.get(key) != value for key, value in settings.items()):
            raise ValueError("Token cache has a different operating point")
        cache.attrs.update(settings)
        group = source[relative.removesuffix(".json")]
        if (
            source.attrs["model"] != name
            or source.attrs["max_length"] != max_length
            or source.attrs["k"] != (k or 0)
            or group["sequence"].asstr()[:].tolist() != sequences
        ):
            raise ValueError("Reference cache/source alignment differs")
        if "ready" in cache and cache["ready"][:].all():
            print("TOKEN_CACHE_ALREADY_COMPLETE", flush=True)
            return
        adapter = load_model(replace(card, nucleotide_limit=max_length), path=model_path, device="cuda")
        try:
            write_token_cache(adapter, sequences, cache, group["pooled"])
        finally:
            adapter.close()
    print(f"TOKEN_CACHE_COMPLETE model={name} task={relative}", flush=True)
