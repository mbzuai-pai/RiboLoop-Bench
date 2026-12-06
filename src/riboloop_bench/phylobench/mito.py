"""Mitochondrial rRNA and tRNA genes from RefSeq GenBank records: one ortholog per gene per genome."""

from __future__ import annotations

import gzip
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

# Codon families of the two duplicated mitochondrial tRNAs, keyed by anticodon (RNA, 5'->3').
_SPLIT_TRNAS = {
    ("Leu", "UAA"): "tRNA-Leu-UUR",
    ("Leu", "UAG"): "tRNA-Leu-CUN",
    ("Ser", "UGA"): "tRNA-Ser-UCN",
    ("Ser", "GCU"): "tRNA-Ser-AGY",
    ("Ser", "UCU"): "tRNA-Ser-AGY",
}
_AMINO = re.compile(r"tRNA-([A-Z][a-z]{2})")
_ANTICODON = re.compile(r"(?:seq:|anticodon[:\s]+)([ACGTUacgtu]{3})")


def rrna_family(qualifiers: dict[str, list[str]]) -> str | None:
    text = " ".join(qualifiers.get("product", []) + qualifiers.get("gene", [])).lower()
    if any(key in text for key in ("12s", "small subunit", "s-rrna", "rrns", "rns", "rnr1")):
        return "12S-rRNA"
    if any(key in text for key in ("16s", "large subunit", "l-rrna", "rrnl", "rnl", "rnr2")):
        return "16S-rRNA"
    return None


def trna_family(qualifiers: dict[str, list[str]]) -> str | None:
    """`tRNA-Xxx`; Leu and Ser are split by anticodon and dropped when it cannot be read."""
    match = _AMINO.search(" ".join(qualifiers.get("product", [])))
    if not match:
        return None
    amino = match.group(1)
    if amino not in {"Leu", "Ser"}:
        return f"tRNA-{amino}"
    anticodon = _ANTICODON.search(" ".join(qualifiers.get("anticodon", []) + qualifiers.get("note", [])))
    if not anticodon:
        return None
    return _SPLIT_TRNAS.get((amino, anticodon.group(1).upper().replace("T", "U")))


def iter_gene_locations(path: Path, clade: str) -> Iterator[dict[str, Any]]:
    """rRNA/tRNA feature locations of `clade` records (release GenBank files omit some sequences)."""
    from Bio import SeqIO

    with gzip.open(path, "rt") as handle:
        parse: Any = SeqIO.parse  # Biopython is untyped
        for record in parse(handle, "genbank"):
            lineage = record.annotations.get("taxonomy", [])
            if clade not in lineage:
                continue
            source = next((f for f in record.features if f.type == "source"), None)
            xrefs = source.qualifiers.get("db_xref", []) if source else []
            taxid = next((int(x.split(":")[1]) for x in xrefs if x.startswith("taxon:")), None)
            genes: dict[str, list[Any]] = {}
            for feature in record.features:
                if feature.type == "rRNA":
                    family = rrna_family(feature.qualifiers)
                elif feature.type == "tRNA":
                    family = trna_family(feature.qualifiers)
                else:
                    continue
                if family:
                    genes.setdefault(family, []).append(feature)
            for family, features in genes.items():
                yield dict(
                    accession=record.id,
                    taxid=taxid,
                    organism=record.annotations.get("organism", ""),
                    lineage=";".join(lineage),
                    family=family,
                    copies=len(features),
                    feature=features[0],
                )


def parse_refseq_mito(gbff: Path, fasta: Path, output: Path, *, clade: str = "Metazoa") -> pd.DataFrame:
    """Every rRNA/tRNA gene of `clade` genomes; genes annotated more than once per genome are kept but flagged."""
    from Bio import SeqIO

    rows = list(iter_gene_locations(gbff, clade))
    wanted = {row["accession"] for row in rows}
    genomes: dict[str, Any] = {}
    with gzip.open(fasta, "rt") as handle:
        parse: Any = SeqIO.parse  # Biopython is untyped
        for record in parse(handle, "fasta"):
            if record.id in wanted:
                genomes[record.id] = record.seq
    for row in rows:
        feature = row.pop("feature")
        genome = genomes.get(row["accession"])
        row["sequence"] = "" if genome is None else str(feature.extract(genome)).upper().replace("T", "U")
    frame = pd.DataFrame(rows)
    frame["length"] = frame.sequence.str.len()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, sep="\t", index=False)
    return frame
