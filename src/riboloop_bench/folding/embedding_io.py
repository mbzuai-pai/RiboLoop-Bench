"""What both embedding writers share: the device they run on and validation of their HDF5 files.

Upstream training reads ``data/embeddings/<model>_<dataset>.h5`` with one dataset per sequence
ID, shaped ``(sequence_length, width)``. A missing, truncated, non-FP32 or non-finite entry must
never reach training.
"""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np


def embedding_device(require_gpu: bool) -> str:
    """Return ``cuda`` when a GPU is visible, else ``cpu`` unless ``require_gpu``.

    Raises:
        RuntimeError: If ``require_gpu`` is set and no GPU is visible.
    """
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if require_gpu:
        raise RuntimeError("No GPU is visible; pass --no-require-gpu to run on CPU")
    return "cpu"


def verify_embeddings(output: h5py.File, data: Any, width: int, *, complete: bool) -> None:
    """Check saved embeddings against the dataset.

    Args:
        output: Open HDF5 file.
        data: Dataset frame with ``id`` and ``sequence`` columns.
        width: Expected embedding width.
        complete: Require every dataset ID to be present (otherwise only check what exists).

    Raises:
        ValueError: On unknown or missing IDs, wrong shape or dtype, or non-finite values.
    """
    lengths = dict(zip(data.id, data.sequence.str.len(), strict=True))
    if set(output) - lengths.keys() or (complete and set(output) != lengths.keys()):
        raise ValueError("Embedding IDs do not match the dataset")
    for name in output:
        values = output[name]
        if values.shape != (lengths[name], width) or values.dtype != np.dtype("float32"):
            raise ValueError(f"Wrong embedding shape or dtype for {name}")
        if not np.isfinite(values[()]).all():
            raise ValueError(f"Nonfinite embedding for {name}")
