"""A frozen mean-pooled feature cache per model, and a timing pilot of the released sequence-level MLP.

The timing is a throughput pilot, not an RNA-Scope result. Official JSON row order, labels and split
membership are retained. Cache files contain FP32 pooled vectors and the exact cropped sequences used to
compute them.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn

from riboloop_bench.common.io import write_csv
from riboloop_bench.models import ModelCard, load_model, nucleotide_states
from riboloop_bench.rnascope.tasks import CLASSIFICATION_KINDS, CONTEXT, TASKS, sequence_text, target
from riboloop_bench.rnascope.upstream.bridge import load_head


def find_cache(roots: list[Path], model: str, task_index: int) -> Path:
    """The first pooled cache under ``roots`` that holds one model's vectors for one task.

    In each root, ``<model>/task-<index>.h5`` wins over ``<model>.h5``; either is used only if it holds the
    task's pooled vectors. Every caller trains the MLP head, which reads pooled vectors, so a per-nucleotide
    cache (``cache-tokens``, for the CNN and ResNet heads) at the same path is passed over.
    """
    pooled = TASKS[task_index][0].removesuffix(".json") + "/pooled"
    passed_over = []
    for root in roots:
        for path in (root / model / f"task-{task_index}.h5", root / f"{model}.h5"):
            if path.is_file():
                with h5py.File(path, "r") as cache:
                    if pooled in cache:
                        return path
                passed_over.append(str(path))
    message = f"No pooled cache of task {task_index} for {model} under {[str(root) for root in roots]}"
    if passed_over:
        message += f"; these hold no pooled vectors of the task (token caches serve only CNN/ResNet): {passed_over}"
    raise FileNotFoundError(message)


def pooling_parity(states: list[torch.Tensor], head_class: Any, device: str) -> float:
    """Compare original masked pooling against cached vectors, including head gradients."""
    width = states[0].shape[1]
    features = torch.zeros(len(states), max(len(s) for s in states), width, device=device)
    mask = torch.zeros(features.shape[:2], device=device)
    for i, state in enumerate(states):
        features[i, : len(state)] = state.to(device)
        mask[i, : len(state)] = 1
    cached = torch.stack([s.float().mean(0) for s in states]).to(device)
    torch.manual_seed(42)
    head = head_class(width, level="Sequence", num_labels=6).to(device)
    online = head(features, mask)
    online.square().mean().backward()
    gradients = [p.grad.detach().clone() for p in head.parameters()]
    head.zero_grad(set_to_none=True)
    replay = head(cached[:, None, :], torch.ones(len(states), 1, device=device))
    replay.square().mean().backward()
    torch.testing.assert_close(online, replay, atol=1e-5, rtol=1e-5)
    for before, parameter in zip(gradients, head.parameters(), strict=True):
        torch.testing.assert_close(before, parameter.grad, atol=1e-5, rtol=1e-5)
    return float((online - replay).abs().max())


def write_features(
    adapter: Any, rows: list[dict[str, Any]], group: Any, maximum: int, batch_size: int, max_tokens: int
) -> tuple[int, float]:
    """Resume missing vectors, using equal-length batches and original record indices."""
    sequences = [sequence_text(row, maximum) for row in rows]
    if "sequence" in group:
        if group["sequence"].asstr()[:].tolist() != sequences:
            raise ValueError("Cached sequences differ from the requested source/length policy")
    else:
        group.create_dataset("sequence", data=sequences, dtype=h5py.string_dtype())
    pending = np.arange(len(rows))
    if "pooled" in group:
        pending = np.flatnonzero(~np.isfinite(group["pooled"][:]).all(axis=1))
    by_sequence: dict[str, list[int]] = defaultdict(list)
    for index in pending:
        by_sequence[sequences[index]].append(int(index))
    by_length: dict[int, list[str]] = defaultdict(list)
    for text in by_sequence:
        by_length[len(text)].append(text)
    begin = time.perf_counter()
    for length, texts in sorted(by_length.items()):
        size = min(batch_size, max_tokens // (length + 2))
        if size < 1:
            raise ValueError("Token budget cannot fit one sequence")
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            states = nucleotide_states(adapter, batch)
            indices = []
            vectors = []
            for sequence, state in zip(batch, states, strict=True):
                vector = state.float().mean(0).numpy()
                if "pooled" not in group:
                    group.create_dataset("pooled", shape=(len(rows), len(vector)), dtype="f4", fillvalue=np.nan)
                indices.extend(by_sequence[sequence])
                vectors.extend([vector] * len(by_sequence[sequence]))
            # One sorted HDF5 assignment per batch avoids a write and flush for every sequence.
            order = np.argsort(indices)
            group["pooled"][np.asarray(indices)[order]] = np.asarray(vectors)[order]
            if start // size % 32 == 0:
                group.file.flush()
        group.file.flush()
    if not np.isfinite(group["pooled"][:]).all():
        raise ValueError("Incomplete or non-finite pooled cache")
    return len(pending), time.perf_counter() - begin


def benchmark_head(
    vectors: np.ndarray[Any, Any],
    rows: list[dict[str, Any]],
    kind: str,
    outputs: int,
    head_class: Any,
    steps: int,
    device: str,
) -> dict[str, float | int]:
    """Time actual training rows with the released MLP/loss and batch 12; no final score."""
    indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    x = torch.from_numpy(vectors[indices]).to(device)
    y = torch.tensor([target(rows[i], kind) for i in indices], device=device)
    if kind not in CLASSIFICATION_KINDS:
        y = y.float()
    torch.manual_seed(42)
    head = head_class(x.shape[1], level="Sequence", num_labels=outputs).to(device)
    initial = head.dense.weight.detach().clone()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler()
    loss_fn: nn.Module = (
        nn.CrossEntropyLoss()
        if kind in CLASSIFICATION_KINDS
        else (nn.BCEWithLogitsLoss() if kind in {"multilabel", "mirna"} else nn.MSELoss())
    )
    batches: list[torch.Tensor] = []
    generator = torch.Generator().manual_seed(42)
    while len(batches) < steps + 20:
        order = torch.randperm(len(indices), generator=generator)
        batches.extend(order[i : i + 12].to(device) for i in range(0, len(order), 12))
    torch.cuda.synchronize()
    started = 0.0
    count = 0
    for step, batch in enumerate(batches[: steps + 20]):
        if step == 20:
            torch.cuda.synchronize()
            started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = head(x[batch, None, :], torch.ones(len(batch), 1, device=device))
            loss = loss_fn(prediction.squeeze(-1) if outputs == 1 else prediction, y[batch])
        scaler.scale(loss).backward()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite pilot loss")
        scaler.step(optimizer)
        scaler.update()
        if step >= 20:
            count += len(batch)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Non-finite pilot head")
    if torch.equal(initial, head.dense.weight):
        raise ValueError("Pilot optimizer did not update the head")
    return {
        "train_rows": len(indices),
        "steps": steps,
        "seconds": elapsed,
        "examples_per_second": count / elapsed,
        "last_loss": float(loss.detach()),
        "estimated_training_epoch_seconds": len(indices) * elapsed / count,
    }


def build_pooled_cache(
    card: ModelCard,
    *,
    model_path: Path | None,
    data_root: Path,
    output: Path,
    upstream: Path,
    task_indices: list[int],
    max_length: int = CONTEXT,
    batch_size: int = 32,
    max_batch_tokens: int = 16384,
    pilot_steps: int = 100,
) -> None:
    """Write one model's pooled cache for ``task_indices``, then time the released MLP on it.

    Inputs are cropped to ``min(max_length, card.nucleotide_limit)`` nucleotides. The timings go to
    ``<output>.pilot.csv``.
    """
    max_length = min(max_length, card.nucleotide_limit)
    name, k = card.alias, card.inference_k
    if min(max_length, batch_size, max_batch_tokens, pilot_steps) < 1:
        raise ValueError("Lengths, batch limits and pilot steps must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("A real CUDA GPU is required")
    tasks = [TASKS[i] for i in task_indices]
    head_class = load_head(upstream)
    adapter = load_model(replace(card, nucleotide_limit=max_length), path=model_path, device="cuda")
    output.parent.mkdir(parents=True, exist_ok=True)
    timings = []
    try:
        samples = [sequence_text(json.loads((data_root / path).read_text())[0], max_length) for path, _, _ in tasks[:3]]
        states = nucleotide_states(adapter, samples)
        error = pooling_parity(states, head_class, "cuda")
        print(f"POOLING_AND_GRADIENT_PARITY_PASS model={name} max_logit_error={error}", flush=True)
        with h5py.File(output, "a") as cache:
            settings = {"model": name, "max_length": max_length, "k": k or 0}
            if len(cache.attrs) and any(cache.attrs.get(key) != value for key, value in settings.items()):
                raise ValueError("Existing cache uses a different model or operating point")
            cache.attrs.update(settings)
            for path, _kind, _labels in tasks:
                rows = json.loads((data_root / path).read_text())
                group = cache.require_group(path.removesuffix(".json"))
                count, elapsed = write_features(adapter, rows, group, max_length, batch_size, max_batch_tokens)
                timings.append(
                    {
                        "task": path,
                        "rows": len(rows),
                        "new_rows": count,
                        "extraction_seconds": elapsed,
                        "truncated_rows": sum(len(r["sequence"]) > max_length for r in rows),
                    }
                )
                print("CACHE_TASK_READY", name, timings[-1], flush=True)
    finally:
        adapter.close()
    print(f"CACHE_COMPLETE model={name}", flush=True)
    with h5py.File(output, "r") as cache:
        for timing, (path, kind, labels) in zip(timings, tasks, strict=True):
            rows = json.loads((data_root / path).read_text())
            timing.update(
                benchmark_head(
                    cache[path.removesuffix(".json")]["pooled"][:], rows, kind, labels, head_class, pilot_steps, "cuda"
                )
            )
            print("MLP_PILOT", name, timing, flush=True)
    write_csv(output.with_suffix(".pilot.csv"), timings)
