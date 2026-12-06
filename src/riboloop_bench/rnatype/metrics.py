"""Paper-compatible RNA-type representation metrics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neighbors import NearestNeighbors

from riboloop_bench.rnatype.data import RfamHit, SequenceRecord, top_rfam_mask

HOUSEKEEPING_TYPES = frozenset({"rRNA", "tRNA", "tmRNA"})
REGULATORY_TYPES = frozenset({"lncRNA", "snoRNA", "miRNA", "pre_miRNA", "siRNA", "snRNA", "piRNA"})
CODING_TYPES = frozenset({"mRNA"})


@dataclass(frozen=True)
class KnnMetrics:
    """Leave-one-out kNN outputs for one label space."""

    accuracy: float
    purity_mean: float
    purity_macro: float
    n_sequences: int
    n_classes: int
    labels: tuple[str, ...]
    purity_per_class: Mapping[str, float]
    classification: Mapping[str, Any]
    confusion_matrix: list[list[int]]
    k: int = 10
    distance: str = "cosine"
    protocol: str = "leave_one_out"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record."""

        return asdict(self)


def _majority_label(labels: NDArray[Any]) -> str:
    values, counts = np.unique(labels, return_counts=True)
    return str(values[int(np.argmax(counts))])


def loo_cosine_knn(embeddings: NDArray[Any], labels: Sequence[str], *, k: int = 10) -> KnnMetrics:
    """Match the released RIBOSPAN leave-one-out cosine kNN implementation."""

    vectors = np.asarray(embeddings, dtype=np.float32)
    targets = np.asarray([str(label) for label in labels], dtype=object)
    if vectors.ndim != 2 or vectors.shape[0] != len(targets):
        raise ValueError("embeddings and labels must have aligned [n, d] / [n] shapes")
    if len(targets) < k + 1:
        raise ValueError(f"need at least k+1 samples, got n={len(targets)} k={k}")
    neighbors = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
    neighbors.fit(vectors)
    neighbor_indices = neighbors.kneighbors(vectors, return_distance=False)[:, 1:]
    neighbor_labels = targets[neighbor_indices]
    point_purity = (neighbor_labels == targets[:, None]).mean(axis=1).astype(np.float64)
    predictions = np.array([_majority_label(row) for row in neighbor_labels], dtype=object)
    classes = tuple(sorted(set(targets.tolist())))
    purity_per_class = {label: float(point_purity[targets == label].mean()) for label in classes}
    matrix = confusion_matrix(targets, predictions, labels=list(classes)).astype(int).tolist()
    return KnnMetrics(
        accuracy=float((predictions == targets).mean()),
        purity_mean=float(point_purity.mean()),
        purity_macro=float(np.mean(list(purity_per_class.values()))),
        n_sequences=int(len(targets)),
        n_classes=len(classes),
        labels=classes,
        purity_per_class=purity_per_class,
        classification=classification_report(
            targets,
            predictions,
            labels=list(classes),
            output_dict=True,
            zero_division=0,
        ),
        confusion_matrix=matrix,
        k=k,
    )


def functional_class(rna_type: str) -> str | None:
    """Map released RNA types to the paper's three functional classes."""

    if rna_type in HOUSEKEEPING_TYPES:
        return "housekeeping"
    if rna_type in REGULATORY_TYPES:
        return "regulatory"
    if rna_type in CODING_TYPES:
        return "coding"
    return None


def _minimum_count_mask(labels: Sequence[str], minimum: int) -> NDArray[np.bool_]:
    counts = Counter(labels)
    keep = {label for label, count in counts.items() if count >= minimum}
    return np.asarray([label in keep for label in labels], dtype=bool)


def label_space_indices(
    records: Sequence[SequenceRecord],
    *,
    space: str,
    minimum_count: int = 20,
    long_threshold: int = 1024,
    rfam: Sequence[RfamHit | None] | None = None,
    rfam_top_k: int = 20,
) -> tuple[NDArray[np.int64], list[str]]:
    """Return exact row indices and labels for one paper label space."""

    name = str(space).lower()
    if name == "overall":
        labels = [record.rna_type for record in records]
        mask = _minimum_count_mask(labels, minimum_count)
        return np.flatnonzero(mask), [label for label, keep in zip(labels, mask, strict=True) if keep]
    if name == "functional":
        pairs = [
            (record.index, label) for record in records if (label := functional_class(record.rna_type)) is not None
        ]
        return np.asarray([index for index, _ in pairs], dtype=np.int64), [label for _, label in pairs]
    if name == "regulatory":
        pairs = [(record.index, record.rna_type) for record in records if record.rna_type in REGULATORY_TYPES]
        return np.asarray([index for index, _ in pairs], dtype=np.int64), [label for _, label in pairs]
    if name == "long":
        selected = [record for record in records if record.original_length > long_threshold]
        selected_labels = [record.rna_type for record in selected]
        mask = _minimum_count_mask(selected_labels, minimum_count)
        return (
            np.asarray(
                [record.index for record, keep in zip(selected, mask, strict=True) if keep],
                dtype=np.int64,
            ),
            [label for label, keep in zip(selected_labels, mask, strict=True) if keep],
        )
    if name == "rfam":
        if rfam is None or len(rfam) != len(records):
            raise ValueError("Rfam label space requires one mapping entry per record")
        rfam_mask, _ = top_rfam_mask(rfam, top_k=rfam_top_k)
        indices = np.flatnonzero(np.asarray(rfam_mask, dtype=bool))
        labels = [hit.rfam_id for hit in (rfam[int(index)] for index in indices) if hit is not None]
        return indices, labels
    raise ValueError(f"unknown RNA-type label space: {space}")


def evaluate_rna_type_spaces(
    embeddings: NDArray[Any],
    records: Sequence[SequenceRecord],
    *,
    rfam: Sequence[RfamHit | None],
    k: int = 10,
    minimum_count: int = 20,
    long_threshold: int = 1024,
    rfam_top_k: int = 20,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, KnnMetrics]:
    """Evaluate the five paper label spaces on one frozen embedding matrix."""

    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(records):
        raise ValueError("embedding matrix does not match the released sequence rows")
    results: dict[str, KnnMetrics] = {}
    for space in ("overall", "functional", "regulatory", "long", "rfam"):
        indices, labels = label_space_indices(
            records,
            space=space,
            minimum_count=minimum_count,
            long_threshold=long_threshold,
            rfam=rfam,
            rfam_top_k=rfam_top_k,
        )
        if expected_counts and int(expected_counts[space]) != len(indices):
            raise ValueError(f"{space} label-space count mismatch: {len(indices)} != {expected_counts[space]}")
        results[space] = loo_cosine_knn(vectors[indices], labels, k=k)
    return results
