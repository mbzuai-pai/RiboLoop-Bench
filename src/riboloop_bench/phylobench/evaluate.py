"""Score representations on a species split: per-gene and multi-gene quartet accuracy, clock and clade recovery.

Post-processing (pooling x transform x distance, and k for k-mers) is chosen per representation on the dev split
(by :mod:`riboloop_bench.phylobench.pipeline`) and then applied unchanged to the test split. The same grid is
offered to every model and to the baselines.
"""

from __future__ import annotations

import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riboloop_bench.phylobench.metrics import (
    STRATA,
    clade_recovery,
    clock_correlation,
    distance_matrix,
    divergence_matrix,
    four_point,
    kmer_features,
    quartet_pair_distances,
    sample_quartets,
    transform,
)

Array = np.ndarray[Any, Any]
Features = dict[str, Array]  # RNA family -> (species x dim), rows in species-table order
CONFIGS = tuple((mode, metric) for mode in ("raw", "center", "zscore", "whiten") for metric in ("cosine", "euclidean"))
KMERS = (3, 4, 5, 6)
MAX_SEGMENT_K = 5  # segmented 6-mer profiles would be 8 x 4,096 dimensions
ALL = "all genes"


def model_features(path: Path, species_ids: list[str], families: list[str], *, key: str = "pooled") -> Features:
    """Rows in `species_ids` order. `layers` keeps (blocks, n, d); `segments` is flattened to (n, S*d)."""
    with np.load(path) as saved:
        index = {i: n for n, i in enumerate(saved["ids"].tolist())}
        values = saved[key]
    out = {}
    for family in families:
        rows = [index[f"{s}|{family}"] for s in species_ids]
        picked = values[..., rows, :] if key == "layers" else values[rows]
        if key == "segments":
            picked = picked.reshape(len(rows), -1)
        out[family] = np.asarray(picked, dtype=np.float32)
    return out


def segment_count(path: Path) -> int:
    """Segments S stored in an `extract` file (0 if none), read from the array header without loading it."""
    with zipfile.ZipFile(path) as archive:
        if "segments.npy" not in archive.namelist():
            return 0
        with archive.open("segments.npy") as handle:
            major, _ = np.lib.format.read_magic(handle)
            read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
            shape, _, _ = read(handle)
    return int(shape[1])


def kmer_representation(
    sequences: pd.DataFrame, species_ids: list[str], families: list[str], k: int, *, segments: int = 0
) -> Features:
    """k-mer frequencies; with `segments`, one profile per relative-position bin, concatenated."""
    table = sequences.set_index(["species_id", "family"]).sequence
    out = {}
    for family in families:
        texts = [table[(s, family)] for s in species_ids]
        if not segments:
            out[family] = kmer_features(texts, k).astype(np.float32)
            continue
        parts = [np.array_split(np.arange(len(t)), segments) for t in texts]
        blocks = [
            kmer_features([t[p[0] : p[-1] + 1] for t, p in zip(texts, (q[b] for q in parts), strict=True)], k)
            for b in range(segments)
        ]
        out[family] = np.concatenate(blocks, axis=1).astype(np.float32)
    return out


def unit_mean(matrix: Array) -> Array:
    """Scale a distance matrix to mean 1 off the diagonal, so every gene weighs the same."""
    mean = float(matrix[~np.eye(len(matrix), dtype=bool)].mean())
    return matrix / (mean or 1.0)


def family_distances(features: Features, mode: str, metric: str) -> dict[str, Callable[..., Array]]:
    """Per-family pair-distance lookups, each scaled to mean 1 off the diagonal (equal gene weight).

    Full matrices (one matrix product per gene) are much cheaper than gathering ~10^5 high-dimensional pairs.
    """
    out = {}
    for family, values in features.items():
        # Cast before scaling: exact distance ties are broken in float32, so scores reproduce exactly.
        matrix = unit_mean(distance_matrix(transform(values, mode), metric).astype(np.float32))

        def distance(a: Array, b: Array, m: Array = matrix) -> Array:
            return np.asarray(m[a, b], dtype=np.float64)

        out[family] = distance
    return out


def score(
    features: Features, quartets: pd.DataFrame, mode: str, metric: str, *, keep: dict[str, Array] | None = None
) -> pd.DataFrame:
    """Quartet accuracy per gene and for the multi-gene average distance, per stratum and macro over strata."""
    distances = family_distances(features, mode, metric)
    # The six quartet pair distances per gene are computed once and reused for the gene average.
    per_gene = {f: quartet_pair_distances(dist, quartets) for f, dist in distances.items()}
    per_gene[ALL] = [np.mean([per_gene[f][i] for f in distances], axis=0) for i in range(6)]
    topology = quartets.topology.to_numpy()
    rows = []
    for family, six in per_gene.items():
        correct = four_point(six, topology)
        if keep is not None:
            keep[family] = correct  # per-quartet scores, for paired comparisons between representations
        by_stratum = pd.Series(correct).groupby(quartets.stratum.to_numpy()).mean()
        for stratum, value in by_stratum.items():
            rows.append(dict(family=family, stratum=stratum, accuracy=float(value)))
        rows.append(dict(family=family, stratum="macro", accuracy=float(by_stratum.reindex(STRATA).mean())))
    return pd.DataFrame(rows)


def matrices(features: Features, mode: str, metric: str) -> dict[str, Array]:
    """Full distance matrices (each scaled to mean 1 off the diagonal) and their gene average."""
    out: dict[str, Array] = {}
    for family, values in features.items():
        out[family] = unit_mean(distance_matrix(transform(values, mode), metric))
    out[ALL] = np.mean([out[f] for f in features], axis=0)
    return out


def panel_metrics(
    distance: dict[str, Array], panel: pd.DataFrame, times: Array, genes: list[str]
) -> tuple[pd.DataFrame, dict[str, Array]]:
    """Clock and clade recovery per gene, plus per-anchor clock correlations keyed `clock|<gene>`."""
    rows, anchors = [], {}
    for gene in genes:
        rho, values = clock_correlation(distance[gene], times)
        anchors[f"clock|{gene}"] = values
        rows.append(dict(family=gene, clock_rho=rho, clade_recovery=clade_recovery(distance[gene], panel)))
    return pd.DataFrame(rows), anchors


def quartets_for(species: pd.DataFrame, split: str, per_stratum: int, seed: int) -> pd.DataFrame:
    subset = species[species.split == split]
    quartets = sample_quartets(subset, per_stratum, seed=seed)
    # Species ids are stored too, so a reordered or rebuilt species table is detected (see run.py load_inputs).
    for column in "abcd":
        quartets[f"{column}_id"] = subset.index.to_numpy()[quartets[column].to_numpy()]
    return quartets


def clock_times(folder: Path, panel: pd.DataFrame, filename: str = "clock_node_ages.tsv") -> Array:
    ages = pd.read_csv(folder / filename, sep="\t").set_index("node").age
    return divergence_matrix(panel, ages)
