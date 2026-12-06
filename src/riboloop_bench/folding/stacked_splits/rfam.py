"""Read ``cmscan`` hits and the Rfam clan table."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

#: Position of the E-value in a ``cmscan --tblout`` row.
EVALUE_FIELD = 15


def iter_hits(tbl_dir: Path) -> Iterator[tuple[str, str, str, float]]:
    """Yield ``(family name, accession, query, E-value)`` of every hit, reading ``*.tbl`` files in sorted order."""
    for path in sorted(tbl_dir.glob("*.tbl")):
        with open(path) as handle:
            for line in handle:
                if line.startswith("#"):
                    continue
                fields = line.split(maxsplit=17)
                yield fields[0], fields[1], fields[2], float(fields[EVALUE_FIELD])


def best_hits(tbl_dir: Path, cutoff: float) -> dict[str, tuple[str, str, float]]:
    """Return each query's best hit below ``cutoff`` as ``(accession, family name, E-value)``.

    Equal E-values go to the smaller family name.
    """
    best: dict[str, tuple[str, str, float]] = {}
    for name, accession, query, evalue in iter_hits(tbl_dir):
        if evalue < cutoff and (query not in best or (evalue, name) < (best[query][2], best[query][1])):
            best[query] = (accession, name, evalue)
    return best


def read_clans(clanin: Path) -> dict[str, str]:
    """Return ``{family name: clan accession}`` from ``Rfam.clanin``."""
    clans: dict[str, str] = {}
    for line in clanin.read_text().splitlines():
        if not line.strip():
            continue
        clan, *families = line.split()
        for family in families:
            clans[family] = clan.rstrip(":")
    return clans


def sequences_to_rescan(
    sequences: dict[str, str], tbl_dir: Path, *, evalue: float = 1.0, max_length: int = 64
) -> list[str]:
    """Return the sequences with no hit, or shorter than ``max_length`` with no hit below ``evalue``."""
    seen: set[str] = set()
    strong: set[str] = set()
    for _, _, query, hit_evalue in iter_hits(tbl_dir):
        seen.add(query)
        if hit_evalue < evalue:
            strong.add(query)
    return [
        name
        for name, sequence in sequences.items()
        if name not in seen or (name not in strong and len(sequence) < max_length)
    ]
