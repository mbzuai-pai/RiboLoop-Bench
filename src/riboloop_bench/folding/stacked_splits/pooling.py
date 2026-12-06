"""Pool the released Folding tables into the inputs of the split pipeline, keyed ``<dataset>__<id>``."""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from pathlib import Path

from riboloop_bench.folding.stacked_splits.constants import FOLDING_TABLES


@dataclass(frozen=True)
class PoolRecord:
    """One pooled sequence and its released base pairs (one-based endpoints)."""

    key: str
    dataset: str
    id: str
    sequence: str
    base_pairs: list[tuple[int, int]]


def read_pool(data_dir: Path) -> list[PoolRecord]:
    """Read ``ArchiveII.csv``, ``bpRNA.csv`` and ``PDB-RNA.csv`` of ``data_dir``, in that order."""
    records = []
    for dataset in FOLDING_TABLES:
        with open(data_dir / f"{dataset}.csv", newline="") as handle:
            for row in csv.DictReader(handle):
                pairs = [(int(i), int(j)) for i, j in ast.literal_eval(row["base_pairs"])]
                sequence = row["sequence"].upper().replace("T", "U")
                records.append(PoolRecord(f"{dataset}__{row['id']}", dataset, row["id"], sequence, pairs))
    return records


def write_pool_inputs(records: list[PoolRecord], out_dir: Path, *, chunks: int = 16) -> None:
    """Write ``all.fasta``, ``source_map.tsv`` and ``chunks/chunk_<NN>.fasta``.

    Record ``r`` goes to chunk ``r % chunks``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chunks").mkdir(exist_ok=True)
    with open(out_dir / "all.fasta", "w") as fasta, open(out_dir / "source_map.tsv", "w") as source_map:
        source_map.write("key\tdataset\torig_id\tlength\n")
        for record in records:
            fasta.write(f">{record.key}\n{record.sequence}\n")
            source_map.write(f"{record.key}\t{record.dataset}\t{record.id}\t{len(record.sequence)}\n")
    for index in range(chunks):
        with open(out_dir / "chunks" / f"chunk_{index:02d}.fasta", "w") as handle:
            for record in records[index::chunks]:
                handle.write(f">{record.key}\n{record.sequence}\n")


def read_fasta(path: Path) -> dict[str, str]:
    """Read a FASTA file into ``{name: sequence}``, keeping the order of the file."""
    sequences: dict[str, str] = {}
    name = ""
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].strip()
            sequences[name] = ""
        elif line.strip():
            sequences[name] += line.strip()
    return sequences
