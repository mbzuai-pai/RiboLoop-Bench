"""Link the pooled sequences into connected components, with sequence, Rfam family and Rfam clan links in one graph."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from riboloop_bench.folding.stacked_splits.rfam import iter_hits


class UnionFind:
    """Disjoint sets over hashable nodes, with path halving."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, node: str) -> str:
        self.parent.setdefault(node, node)
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, first: str, second: str) -> None:
        self.parent[self.find(first)] = self.find(second)


def sequence_groups(sequences: dict[str, str]) -> dict[str, str]:
    """Return ``{key: group}``; identical sequences share the group named by their smallest key."""
    first: dict[str, str] = {}
    for key in sorted(sequences):
        first.setdefault(sequences[key].upper().replace("T", "U"), key)
    return {key: first[sequences[key].upper().replace("T", "U")] for key in sequences}


def blast_links(path: Path, min_coverage: float) -> list[tuple[str, str]]:
    """Return the query-subject pairs of a BLAST table whose hit covers ``min_coverage`` of the shorter sequence."""
    links = []
    with open(path) as handle:
        for line in handle:
            query, subject, _, alignment, query_length, subject_length, _, _ = line.split()
            if query != subject and int(alignment) / min(int(query_length), int(subject_length)) >= min_coverage:
                links.append((query, subject))
    return links


def read_links(path: Path) -> list[tuple[str, str]]:
    """Read extra links, one ``query<TAB>target`` pair per line."""
    with open(path) as handle:
        return [
            (fields[0], fields[1]) for fields in (line.rstrip("\n").split("\t") for line in handle) if len(fields) >= 2
        ]


def build_components(
    groups: dict[str, str],
    *,
    links: Iterable[tuple[str, str]],
    tbl_dir: Path,
    clanin: Path,
    family_evalue: float,
    attach_evalue: float,
) -> dict[str, list[str]]:
    """Join the sequences by ``links``, by Rfam family and by Rfam clan; return ``{component: keys}``.

    A sequence with no ``cmscan`` hit below ``family_evalue`` joins the family of its best hit if that is below
    ``attach_evalue``. Components are numbered ``component_1``, ... by decreasing size, ties by smallest key.
    """
    sets = UnionFind()
    for group in groups.values():
        sets.find(group)
    for first, second in links:
        sets.union(groups[first], groups[second])
    best: dict[str, tuple[str, float]] = {}
    accession_of: dict[str, str] = {}
    linked: set[str] = set()
    for name, accession, query, evalue in iter_hits(tbl_dir):
        accession_of[name] = accession
        if evalue < family_evalue:
            sets.union(groups[query], "F:" + accession)
            linked.add(groups[query])
        if query not in best or (evalue, accession) < (best[query][1], best[query][0]):
            best[query] = (accession, evalue)
    for query, (accession, evalue) in sorted(best.items(), key=lambda item: (item[1][1], item[1][0], item[0])):
        if groups[query] not in linked and evalue < attach_evalue:
            sets.union(groups[query], "F:" + accession)
            linked.add(groups[query])
    for line in clanin.read_text().splitlines():  # Rfam.clanin rows: clan accession, then its family names
        families = ["F:" + accession_of[name] for name in line.split()[1:] if name in accession_of]
        for family in families[1:]:
            sets.union(family, families[0])
    members: dict[str, list[str]] = defaultdict(list)
    for key, group in groups.items():
        members[sets.find(group)].append(key)
    ranked = sorted(members.values(), key=lambda keys: (-len(keys), min(keys)))
    return {f"component_{index}": sorted(keys) for index, keys in enumerate(ranked, 1)}
