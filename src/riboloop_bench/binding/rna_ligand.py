"""RNA-ligand binding sites: load the tables, group the pairs, and split them.

A pair is one RNA sequence with one ligand and a per-residue label. Pairs with a homologous sequence (BLASTN hits
in ``blast_hits.csv``) or the same ligand are held together as the protocol asks, and whole groups go to a
partition. :func:`release` makes the three released splits and :func:`write_release` writes them.
"""

from __future__ import annotations

import csv
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from riboloop_bench.common.io import write_csv
from riboloop_bench.common.paths import repository_root

DATA_DIR = repository_root() / "configs" / "binding" / "rna_ligand"
DATA_ENV = "RIBOLOOP_RNA_LIGAND_DIR"
PARTITIONS = ("train", "valid", "test")
RATIOS = (0.7, 0.1, 0.2)
MIN_IDENTITY, MIN_COVERAGE = 30.0, 0.8
# name -> (hold homologous sequences together, hold the same ligand together)
PROTOCOLS = {"sequence": (True, False), "ligand": (False, True), "sequence_ligand": (True, True)}
CLUSTER_FILE = "clusters.csv"
SPLIT_FILES = {name: f"split_{name}_70_10_20.csv" for name in PROTOCOLS}


def data_dir(path: str | os.PathLike[str] | None = None) -> Path:
    """Return the data directory: ``path``, else ``$RIBOLOOP_RNA_LIGAND_DIR``, else the one in the repo."""
    if path is None:
        path = os.environ.get(DATA_ENV) or DATA_DIR
    return Path(path)


def read_table(path: Path) -> list[dict[str, str]]:
    """Read one CSV into a list of dictionaries, whatever the size of a cell."""
    csv.field_size_limit(10**8)
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class UnionFind:
    """Disjoint sets with path halving."""

    def __init__(self) -> None:
        self.parent: dict[Any, Any] = {}

    def find(self, node: Any) -> Any:
        self.parent.setdefault(node, node)
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, first: Any, second: Any) -> None:
        self.parent[self.find(first)] = self.find(second)


def sequence_components(
    hits: list[dict[str, str]], sequence_groups: set[str], min_identity: float, min_coverage: float
) -> dict[str, str]:
    """Return the homology component of every sequence group.

    An edge needs ``min_identity`` percent identity over ``min_coverage`` of the shorter sequence.
    """
    sets = UnionFind()
    for hit in hits:
        query, subject = hit["query"], hit["subject"]
        if query == subject:
            continue
        shorter = min(int(hit["query_length"]), int(hit["subject_length"]))
        if float(hit["identity"]) >= min_identity and int(hit["alignment_length"]) / shorter >= min_coverage:
            sets.union(query, subject)
    return {group: str(sets.find(group)) for group in sequence_groups}


def pair_components(
    pairs: list[dict[str, str]],
    components: dict[str, str],
    *,
    use_sequence: bool = True,
    use_ligand: bool = True,
) -> list[str]:
    """Return the component of every pair, joining pairs with homologous sequences and pairs with the same ligand.

    Raises:
        ValueError: If neither relation is used.
    """
    if not (use_sequence or use_ligand):
        raise ValueError("Group the pairs by their sequence, their ligand or both")
    sets = UnionFind()
    for index, pair in enumerate(pairs):
        if use_sequence:
            sets.union(("pair", index), ("sequence", components[pair["sequence_group"]]))
        if use_ligand:
            sets.union(("pair", index), ("ligand", pair["ligand_id"]))
    return [str(sets.find(("pair", index))) for index in range(len(pairs))]


def split_pairs(components: list[str], ratios: tuple[float, ...]) -> list[str]:
    """Assign every pair to a partition, keeping each component whole, largest first.

    Raises:
        ValueError: If the ratios are not one share per partition summing to 1.
    """
    if len(ratios) != len(PARTITIONS) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"Need {len(PARTITIONS)} ratios summing to 1, got {ratios}")
    members: dict[str, list[int]] = defaultdict(list)
    for index, component in enumerate(components):
        members[component].append(index)
    assigned: list[list[int]] = [[] for _ in ratios]
    for key in sorted(members, key=lambda name: (-len(members[name]), name)):
        deficit = [ratios[index] * len(components) - len(assigned[index]) for index in range(len(ratios))]
        assigned[deficit.index(max(deficit))].extend(members[key])
    out = [""] * len(components)
    for name, indices in zip(PARTITIONS, assigned, strict=True):
        for index in indices:
            out[index] = name
    return out


def leakage(pairs: list[dict[str, str]], components: dict[str, str], split: list[str]) -> dict[str, dict[str, int]]:
    """Count how many valid and test pairs share a sequence, a homology component or a ligand with train."""
    train = [index for index, name in enumerate(split) if name == "train"]
    seen = {
        "sequence": {pairs[index]["sequence_group"] for index in train},
        "homolog": {components[pairs[index]["sequence_group"]] for index in train},
        "ligand": {pairs[index]["ligand_id"] for index in train},
    }
    report: dict[str, dict[str, int]] = {}
    for name in PARTITIONS[1:]:
        part = [index for index, value in enumerate(split) if value == name]
        report[name] = {
            "n": len(part),
            "sequence": sum(1 for index in part if pairs[index]["sequence_group"] in seen["sequence"]),
            "homolog": sum(1 for index in part if components[pairs[index]["sequence_group"]] in seen["homolog"]),
            "ligand": sum(1 for index in part if pairs[index]["ligand_id"] in seen["ligand"]),
        }
    return report


def release(
    pairs: list[dict[str, str]], hits: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Return the rows of ``clusters.csv`` and of each released split, keyed by protocol."""
    lengths = {pair["sequence_group"]: int(pair["length"]) for pair in pairs}
    components = sequence_components(hits, set(lengths), MIN_IDENTITY, MIN_COVERAGE)
    cluster_of: dict[str, int] = {}
    sizes: dict[str, int] = defaultdict(int)
    for group in sorted(lengths, key=int):
        cluster_of.setdefault(components[group], len(cluster_of))
        sizes[components[group]] += 1
    clusters = [
        {
            "sequence_group": group,
            "cluster": cluster_of[components[group]],
            "cluster_size": sizes[components[group]],
            "length": lengths[group],
        }
        for group in sorted(lengths, key=int)
    ]
    splits: dict[str, list[dict[str, Any]]] = {}
    for name, (use_sequence, use_ligand) in PROTOCOLS.items():
        roots = pair_components(pairs, components, use_sequence=use_sequence, use_ligand=use_ligand)
        number: dict[str, int] = {}
        for root in roots:
            number.setdefault(root, len(number))
        split = split_pairs(roots, RATIOS)
        splits[name] = [
            {
                "pair_id": pair["pair_id"],
                "sequence_group": pair["sequence_group"],
                "ligand_id": pair["ligand_id"],
                "split": part,
                "component": number[root],
            }
            for pair, part, root in zip(pairs, split, roots, strict=True)
        ]
    return clusters, splits


def write_release(data: Path, output: Path) -> None:
    """Write ``clusters.csv`` and the three split files into ``output`` from ``pairs.csv`` and ``blast_hits.csv`` in
    ``data``, and print each split's partition sizes and what its valid and test pairs share with train."""
    pairs = read_table(data / "pairs.csv")
    hits = read_table(data / "blast_hits.csv")
    clusters, splits = release(pairs, hits)
    write_csv(output / CLUSTER_FILE, clusters)
    components = sequence_components(hits, {pair["sequence_group"] for pair in pairs}, MIN_IDENTITY, MIN_COVERAGE)
    print(f"{len({row['cluster'] for row in clusters})} homology clusters over {len(clusters)} sequences")
    for name, rows in splits.items():
        write_csv(output / SPLIT_FILES[name], rows)
        names = [row["split"] for row in rows]
        groups = Counter(row["component"] for row in rows)
        report = leakage(pairs, components, names)
        print(
            f"\n{name}: {len(groups)} groups, largest {max(groups.values())} ({max(groups.values()) / len(pairs):.0%})"
        )
        print(f"{'':7s}{'pairs':>6s}{'seqs':>6s}{'ligands':>8s}{'len med':>8s}{'bind':>7s}", end="")
        print("   seen in train: seq/homolog/ligand")
        for part in PARTITIONS:
            members = [pair for pair, value in zip(pairs, names, strict=True) if value == part]
            lengths = [int(pair["length"]) for pair in members]
            fraction = statistics.mean(int(pair["n_binding"]) / int(pair["length"]) for pair in members)
            counts = report.get(part)
            tail = (
                "" if counts is None else f"   {counts['sequence']:>3d} {counts['homolog']:>6d} {counts['ligand']:>6d}"
            )
            sequences = len({pair["sequence_group"] for pair in members})
            ligands = len({pair["ligand_id"] for pair in members})
            print(
                f"{part:7s}{len(members):6d}{sequences:6d}{ligands:8d}{statistics.median(lengths):8.0f}{fraction:7.1%}{tail}"
            )
    print(f"\nWrote {output / CLUSTER_FILE} and {', '.join(SPLIT_FILES.values())}")
