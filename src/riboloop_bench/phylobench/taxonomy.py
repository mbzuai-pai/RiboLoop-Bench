"""NCBI taxonomy lineages, the induced species tree, and TimeTree node ages."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

RANKS = ("superkingdom", "kingdom", "phylum", "class", "order", "family", "genus", "species")


class Taxonomy:
    """Parent/rank/name tables of an NCBI taxdump, restricted to the lineages actually requested."""

    def __init__(self, parent: dict[int, int], rank: dict[int, str], merged: dict[int, int]) -> None:
        self.parent, self.rank, self.merged = parent, rank, merged
        self.name: dict[int, str] = {}

    @classmethod
    def from_taxdump(cls, folder: Path) -> Taxonomy:
        parent: dict[int, int] = {}
        rank: dict[int, str] = {}
        with open(folder / "nodes.dmp") as handle:
            for line in handle:
                fields = line.split("\t|\t", 3)
                taxid = int(fields[0])
                parent[taxid] = int(fields[1])
                rank[taxid] = fields[2]
        merged: dict[int, int] = {}
        with open(folder / "merged.dmp") as handle:
            for line in handle:
                old, new = line.rstrip("\t|\n").split("\t|\t")
                merged[int(old)] = int(new)
        return cls(parent, rank, merged)

    def load_names(self, folder: Path, taxids: Iterable[int]) -> None:
        wanted = set(taxids)
        with open(folder / "names.dmp") as handle:
            for line in handle:
                fields = line.rstrip("\t|\n").split("\t|\t")
                if fields[3] == "scientific name" and int(fields[0]) in wanted:
                    self.name[int(fields[0])] = fields[1]

    def resolve(self, taxid: int) -> int | None:
        taxid = self.merged.get(taxid, taxid)
        return taxid if taxid in self.parent else None

    def lineage(self, taxid: int) -> list[int]:
        """Root-to-leaf taxids (the root node 1 excluded)."""
        path = []
        while taxid != 1:
            path.append(taxid)
            taxid = self.parent[taxid]
        return path[::-1]

    def ranked(self, lineage: list[int]) -> dict[str, int]:
        return {self.rank[t]: t for t in lineage if self.rank[t] in RANKS}


def lineage_table(taxonomy: Taxonomy, taxids: Iterable[int]) -> pd.DataFrame:
    """One row per input taxid: resolved taxid, ';'-joined lineage and the standard-rank taxids."""
    rows = []
    for taxid in taxids:
        resolved = taxonomy.resolve(int(taxid))
        if resolved is None:
            rows.append(dict(input_taxid=taxid, taxid=None, lineage=""))
            continue
        path = taxonomy.lineage(resolved)
        ranked = taxonomy.ranked(path)
        rows.append(
            dict(
                input_taxid=taxid, taxid=resolved, lineage=";".join(map(str, path)), **{r: ranked.get(r) for r in RANKS}
            )
        )
    return pd.DataFrame(rows)


def internal_nodes(lineages: dict[str, list[int]]) -> dict[int, tuple[str, str]]:
    """For every lineage node that splits the leaves, one leaf pair whose last common ancestor it is."""
    children: dict[int, dict[int, str]] = {}
    for leaf, path in lineages.items():
        for node, child in zip(path, path[1:], strict=False):
            children.setdefault(node, {}).setdefault(child, leaf)
        children.setdefault(path[-1], {}).setdefault(-1, leaf)  # a leaf ending at an internal node
    pairs = {}
    for node, below in children.items():
        if len(below) > 1:
            first, second = list(below.values())[:2]
            pairs[node] = (first, second)
    return pairs


def timetree_pairwise(taxid_a: int, taxid_b: int, *, retries: int = 4, pause: float = 1.0) -> float | None:
    """TimeTree precomputed median divergence time (Myr) of two taxa, or None if unavailable."""
    import urllib.request

    url = f"https://timetree.org/api/pairwise/{taxid_a}/{taxid_b}"
    error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                lines = response.read().decode().strip().splitlines()
            if len(lines) >= 2 and lines[0].startswith("taxon_a_id"):
                header, values = lines[0].split(","), lines[1].split(",")
                age = dict(zip(header, values, strict=False)).get("precomputed_age", "")
                return float(age) if age not in ("", "NA") else None
        except Exception as caught:  # network and parse errors are retried, then reported below
            error = caught
        time.sleep(pause * (attempt + 1))
    if error is not None:
        print(f"TimeTree {taxid_a}/{taxid_b}: no answer after {retries} tries ({error})", file=sys.stderr, flush=True)
    return None
