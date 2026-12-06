"""Final nucleotide states of any carded model (``configs/models.yaml``) for the Folding inputs.

Writes one float32 dataset per sequence ID, shaped ``(length, hidden size)``, resumes an interrupted file and checks
the finished one. Inputs are upper-cased with T mapped to U and must fit the model's context unwindowed (at most
:data:`CONTEXT` nucleotides). Runs on a CUDA or ROCm GPU, or on CPU when ``require_gpu`` is off.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import h5py
import pandas as pd

from riboloop_bench.folding.embedding_io import embedding_device, verify_embeddings
from riboloop_bench.models import ModelCard, load_model, nucleotide_states

CONTEXT = 1022
"""Longest input given to any model, in nucleotides (every released Folding sequence fits)."""


def extract_adapter_embeddings(
    card: ModelCard,
    input_path: Path,
    output: Path,
    *,
    model_path: Path | None = None,
    batch_size: int = 8,
    limit: int | None = None,
    precision: str = "float32",
    require_gpu: bool = True,
) -> None:
    """Embed every sequence of ``input_path`` (``id`` and ``sequence`` columns) into the HDF5 file ``output``.

    Args:
        card: Model card, at the operating point to embed with.
        input_path: Folding dataset CSV.
        output: HDF5 file to create or extend, ``<upstream>/data/embeddings/<name>_<dataset>.h5``.
        model_path: Local snapshot or checkpoint (default: the card's ``path_env`` or ``source``).
        batch_size: Sequences per forward pass; sequences are length-sorted first.
        limit: Embed only the first ``limit`` rows; use a separate output path for smoke runs.
        precision: Plain ``float32`` (default; the reported Folding embeddings) or ``bfloat16`` autocast on CUDA;
            the Fairseq models (ERNIE-RNA, HydraRNA) run only in ``bfloat16``.
        require_gpu: Refuse to run without a GPU; ``False`` falls back to CPU.

    Raises:
        RuntimeError: If a GPU is required but none is visible.
        AdapterError: If the model does not return one finite state per nucleotide.
        ValueError: If an input exceeds the context, or the finished file misses a sequence or holds a wrong one.
    """
    data = pd.read_csv(input_path, usecols=["id", "sequence"], dtype={"id": str})
    if limit is not None:
        data = data.iloc[:limit].copy()
    data["sequence"] = data["sequence"].str.upper().str.replace("T", "U")
    context = min(CONTEXT, card.nucleotide_limit)
    if data.sequence.str.len().max() > context:
        raise ValueError(f"Folding inputs exceed the full-length context of {card.alias}")
    device = embedding_device(require_gpu)
    adapter = load_model(replace(card, nucleotide_limit=context), path=model_path, device=device)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with h5py.File(output, "a") as handle:
            pending = data[~data.id.isin(handle.keys())].copy()
            pending = pending.assign(length=pending.sequence.str.len()).sort_values("length")
            for start in range(0, len(pending), batch_size):
                batch = pending.iloc[start : start + batch_size]
                states = nucleotide_states(adapter, batch.sequence.tolist(), precision=precision)
                for seq_id, hidden in zip(batch.id, states, strict=True):
                    handle.create_dataset(seq_id, data=hidden.numpy())
                print(f"EMBEDDED {len(handle)}/{len(data)} {card.alias} {input_path.stem}", flush=True)
            width = handle[str(data.iloc[0].id)].shape[1]
            verify_embeddings(handle, data, width, complete=True)
    finally:
        adapter.close()
