"""Distances from embeddings, and their agreement with taxonomy (quartets, clades) and divergence time (clock)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

Array = np.ndarray[Any, Any]
# Quartet strata: the deepest standard rank shared by all four species.
STRATA = ("family", "order", "class", "above class")


# ---------------------------------------------------------------------------------------------- features


def transform(features: Array, mode: str, *, components: int = 64) -> Array:
    """Per-family post-processing fitted on the evaluated species only (no labels involved)."""
    features = features.astype(np.float64)
    if mode == "raw":
        return features
    centered = features - features.mean(axis=0)
    if mode == "center":
        return centered
    if mode == "zscore":
        scale = centered.std(axis=0)
        return centered / np.where(scale > 0, scale, 1.0)
    if mode == "whiten":
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        keep = min(components, int((s > 1e-9 * s[0]).sum()))
        return np.asarray(u[:, :keep] * np.sqrt(len(features)))
    raise ValueError(f"Unknown transform: {mode}")


def distance_matrix(features: Array, metric: str) -> Array:
    if metric == "euclidean":
        squared = (features**2).sum(axis=1)
        return np.asarray(np.sqrt(np.maximum(squared[:, None] + squared[None] - 2 * features @ features.T, 0)))
    normed = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    return np.asarray(np.clip(1 - normed @ normed.T, 0, 2))


def kmer_features(sequences: list[str], k: int) -> Array:
    alphabet = {"A": 0, "C": 1, "G": 2, "U": 3}
    counts = np.zeros((len(sequences), 4**k))
    for row, sequence in enumerate(sequences):
        codes = np.array([alphabet[c] for c in sequence])
        if len(codes) < k:
            continue
        index = np.zeros(len(codes) - k + 1, dtype=np.int64)
        for offset in range(k):
            index = index * 4 + codes[offset : len(codes) - k + 1 + offset]
        np.add.at(counts[row], index, 1)
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)


# ---------------------------------------------------------------------------------------------- quartets


def common_prefix(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def quartet_topology(lineages: list[tuple[int, ...]]) -> int:
    """0: ab|cd, 1: ac|bd, 2: ad|bc, -1: unresolved by the (possibly multifurcating) reference."""
    cp = {(i, j): common_prefix(lineages[i], lineages[j]) for i in range(4) for j in range(i + 1, 4)}

    def get(i: int, j: int) -> int:
        return cp[(min(i, j), max(i, j))]

    for topology, (a, b, c, d) in enumerate(((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))):
        if (get(a, b) > max(get(a, c), get(a, d))) or (get(c, d) > max(get(c, a), get(c, b))):
            return topology
    return -1


def sample_quartets(species: pd.DataFrame, per_stratum: int, *, seed: int = 0, max_tries: int = 200) -> pd.DataFrame:
    """Resolved reference quartets stratified by shared rank; columns a, b, c, d (row positions), topology, stratum.

    `species` needs `ncbi_lineage` (';'-joined taxids) and rank columns `class`, `order`, `family`, `genus`.
    In a stratum the four species share that rank but not the next lower one, so the resolving node lies
    inside it. A host taxon is drawn uniformly among those that can hold such a quartet. Lineages without a
    class rank (turtles, crocodilians) count their order as the class.
    """
    rng = np.random.default_rng(seed)
    lineages = [tuple(int(t) for t in p.split(";")) for p in species.ncbi_lineage]
    ranks = species[["class", "order", "family", "genus"]].reset_index(drop=True).astype("object")
    ranks["class"] = ranks["class"].where(ranks["class"].notna(), "order:" + ranks["order"].astype(str))
    codes = {r: pd.factorize(ranks[r])[0] for r in ranks}
    levels = {"family": "family", "order": "order", "class": "class", "above class": None}
    lower = {"family": "genus", "order": "family", "class": "order", "above class": "class"}
    rows = []
    for stratum in STRATA:
        rank, below = levels[stratum], lower[stratum]
        groups = (
            [np.arange(len(ranks))]
            if rank is None
            else [np.flatnonzero(codes[rank] == c) for c in np.unique(codes[rank])]
        )
        hosts = [g for g in groups if len(g) >= 4 and np.unique(codes[below][g]).size >= 2]
        accepted: set[tuple[int, ...]] = set()
        tries = 0
        while hosts and len(accepted) < per_stratum and tries < per_stratum * max_tries:
            tries += 1
            host = hosts[rng.integers(len(hosts))]
            pick = tuple(sorted(rng.choice(host, 4, replace=False).tolist()))
            if pick in accepted or np.unique(codes[below][list(pick)]).size < 2:
                continue
            topology = quartet_topology([lineages[i] for i in pick])
            if topology >= 0:
                accepted.add(pick)
                rows.append(dict(a=pick[0], b=pick[1], c=pick[2], d=pick[3], topology=topology, stratum=stratum))
    return pd.DataFrame(rows)


QUARTET_PAIRS = (("a", "b"), ("c", "d"), ("a", "c"), ("b", "d"), ("a", "d"), ("b", "c"))


def quartet_pair_distances(distance: Any, quartets: pd.DataFrame) -> list[Array]:
    """Distances of the six species pairs of every quartet, in `QUARTET_PAIRS` order."""
    return [np.asarray(distance(quartets[x].to_numpy(), quartets[y].to_numpy())) for x, y in QUARTET_PAIRS]


def four_point(six: list[Array], topology: Array) -> Array:
    """Four-point condition: the pairing with the smallest distance sum; ties score 1/3 each."""
    sums = np.stack([six[0] + six[1], six[2] + six[3], six[4] + six[5]])
    winners = np.isclose(sums, sums.min(axis=0)[None], rtol=0, atol=1e-12)
    return np.asarray(winners[topology, np.arange(len(topology))] / winners.sum(axis=0))


# ---------------------------------------------------------------------------------------------- clock


def divergence_matrix(species: pd.DataFrame, node_ages: pd.Series) -> Array:
    """Pairwise TimeTree divergence (Myr) via each pair's deepest shared NCBI node; NaN if undated."""
    lineages = [tuple(int(t) for t in p.split(";")) for p in species.ncbi_lineage]
    n = len(lineages)
    times = np.full((n, n), np.nan)
    for i in range(n):
        times[i, i] = 0.0
        for j in range(i + 1, n):
            node = lineages[i][common_prefix(lineages[i], lineages[j]) - 1]
            times[i, j] = times[j, i] = node_ages.get(node, np.nan)
    return times


def clock_correlation(distance: Array, times: Array) -> tuple[float, Array]:
    """Mean over anchors of Spearman(embedding distance, divergence time) to all other dated species.

    Also returns the per-anchor values (NaN where an anchor has fewer than three dated partners).
    """
    values = np.full(len(distance), np.nan)
    for i in range(len(distance)):
        mask = np.isfinite(times[i]) & (np.arange(len(distance)) != i)
        if mask.sum() >= 3 and np.unique(times[i, mask]).size > 1:
            values[i] = stats.spearmanr(distance[i, mask], times[i, mask]).statistic
    return float(np.nanmean(values)), values


# ---------------------------------------------------------------------------------------------- trees


def neighbor_joining(distance: Array) -> list[tuple[int, int, float, float]]:
    """Saitou-Nei NJ. Returns merges (child_a, child_b, length_a, length_b); new nodes get ids n, n+1, ..."""
    d = distance.astype(np.float64).copy()
    active = list(range(len(d)))
    merges = []
    next_id = len(d)
    ids = list(range(len(d)))
    while len(active) > 2:
        m = len(active)
        sub = d[np.ix_(active, active)]
        totals = sub.sum(axis=1)
        q = (m - 2) * sub - totals[:, None] - totals[None, :]
        np.fill_diagonal(q, np.inf)
        i, j = np.unravel_index(np.argmin(q), q.shape)
        a, b = active[i], active[j]
        la = 0.5 * sub[i, j] + (totals[i] - totals[j]) / (2 * (m - 2))
        lb = sub[i, j] - la
        merges.append((ids[a], ids[b], max(la, 0.0), max(lb, 0.0)))
        new = 0.5 * (d[a] + d[b] - sub[i, j])
        d[a] = new
        d[:, a] = new
        d[a, a] = 0.0
        ids[a] = next_id
        next_id += 1
        active.remove(b)
    a, b = active
    merges.append((ids[a], ids[b], max(d[a, b] / 2, 0.0), max(d[a, b] / 2, 0.0)))
    return merges


def tree_splits(merges: list[tuple[int, int, float, float]], n: int) -> set[frozenset[int]]:
    """Leaf sets below every internal node of the (arbitrarily rooted) NJ tree, as canonical splits."""
    leaves: dict[int, frozenset[int]] = {i: frozenset([i]) for i in range(n)}
    splits = set()
    for k, (a, b, _, _) in enumerate(merges):
        leaves[n + k] = leaves[a] | leaves[b]
        splits.add(canonical(leaves[n + k], n))
    return {s for s in splits if 1 < len(s) < n - 1}


def canonical(side: frozenset[int], n: int) -> frozenset[int]:
    """The split side not containing leaf 0, so rooting does not matter."""
    return frozenset(set(range(n)) - side) if 0 in side else side


def taxonomy_splits(species: pd.DataFrame) -> set[frozenset[int]]:
    lineages = [p.split(";") for p in species.ncbi_lineage]
    n = len(lineages)
    members: dict[str, set[int]] = {}
    for i, path in enumerate(lineages):
        for node in path:
            members.setdefault(node, set()).add(i)
    splits = {canonical(frozenset(s), n) for s in members.values() if 1 < len(s) < n - 1}
    return splits


def clade_recovery(distance: Array, species: pd.DataFrame) -> float:
    """Fraction of NCBI clades (non-trivial taxonomy splits) present as splits of the NJ tree."""
    reference = taxonomy_splits(species)
    return len(reference & tree_splits(neighbor_joining(distance), len(distance))) / max(len(reference), 1)
