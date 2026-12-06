"""One embedding file for the pooled sequences, built from the per-dataset files.

Upstream reads a single ``<model>_<name>.h5`` and gives an all-zero embedding to every ID it cannot find.
``<model>_Pooled.h5`` holds HDF5 external links to the three per-dataset files, so no new embedding run is needed.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import h5py

from riboloop_bench.common.io import write_atomic
from riboloop_bench.folding.stacked_splits.constants import FOLDING_TABLES, POOLED_DATASET


def pooled_embedding_path(embeddings_dir: Path, model: str) -> Path:
    """Return ``<embeddings_dir>/<model>_Pooled.h5``."""
    return embeddings_dir / f"{model}_{POOLED_DATASET}.h5"


def ensure_pooled_embeddings(embeddings_dir: Path, model: str) -> Path:
    """Return the pooled embedding file of a model, creating it beside the per-dataset files if it is missing.

    The file is renamed into place, so tasks that start together never read a half-written one. Raises
    ``FileNotFoundError`` if a per-dataset file is missing.
    """
    path = pooled_embedding_path(embeddings_dir, model)
    if path.is_file():
        return path
    sources = {name: embeddings_dir / f"{model}_{name}.h5" for name in FOLDING_TABLES}
    absent = [source.name for source in sources.values() if not source.is_file()]
    if absent:
        raise FileNotFoundError(f"Embeddings not found in {embeddings_dir}: {', '.join(absent)}")

    def write(temporary: Path) -> None:
        with h5py.File(temporary, "w") as pooled:
            for dataset, source in sources.items():
                with h5py.File(source, "r") as handle:
                    for name in handle:
                        pooled[f"{dataset}__{name}"] = h5py.ExternalLink(source.name, f"/{name}")

    return write_atomic(path, write)


def missing_embedding_ids(path: Path, ids: Iterable[str]) -> list[str]:
    """Return the IDs that cannot be read from an embedding file, following external links."""
    missing = []
    with h5py.File(path, "r") as handle:
        for name in ids:
            try:
                handle[name]
            except (KeyError, OSError):
                missing.append(name)
    return missing
