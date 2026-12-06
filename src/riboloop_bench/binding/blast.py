"""The all-vs-all BLASTN search behind the homology clusters: ``pairs.csv`` in, ``blast_hits.csv`` out.

Needs BLAST+ (``makeblastdb`` and ``blastn``) on ``PATH``; the released hits were made with BLAST+ 2.10.1.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from riboloop_bench.binding.rna_ligand import read_table
from riboloop_bench.common.io import write_csv

# blast_hits.csv columns, one per field of OUTPUT_FORMAT; query and subject are sequence groups.
OUTPUT_FORMAT = "6 qseqid sseqid pident length qlen slen evalue bitscore"
HIT_COLUMNS = [
    "query",
    "subject",
    "identity",
    "alignment_length",
    "query_length",
    "subject_length",
    "evalue",
    "bitscore",
]
BLASTN_OPTIONS = ["-task", "blastn", "-evalue", "1e-3", "-strand", "plus", "-max_target_seqs", "500"]


def write_fasta(pairs: list[dict[str, str]], path: Path) -> int:
    """Write one record per sequence group, named by the group, in the DNA alphabet BLASTN reads; return the count."""
    sequences: dict[str, str] = {}
    for row in pairs:
        sequences.setdefault(row["sequence_group"], row["sequence"])
    with open(path, "w") as out:
        for group, sequence in sorted(sequences.items(), key=lambda item: int(item[0])):
            out.write(f">{group}\n{sequence.replace('U', 'T')}\n")
    return len(sequences)


def read_hits(path: Path) -> list[dict[str, str]]:
    """BLASTN tabular hits without self-hits, sorted by query then subject group."""
    rows = []
    with open(path) as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if fields[0] != fields[1]:
                rows.append(dict(zip(HIT_COLUMNS, fields, strict=True)))
    rows.sort(key=lambda row: (int(row["query"]), int(row["subject"])))
    return rows


def search(data: Path, output: Path, threads: int) -> None:
    """Write ``<output>/blast_hits.csv`` from ``<data>/pairs.csv``."""
    with tempfile.TemporaryDirectory() as name:
        fasta, database, hits = Path(name) / "seqs.fasta", f"{name}/db", Path(name) / "hits.tsv"
        print(f"{write_fasta(read_table(data / 'pairs.csv'), fasta)} sequences", file=sys.stderr)
        index = ["makeblastdb", "-in", str(fasta), "-dbtype", "nucl", "-out", database]
        subprocess.run(index, check=True, stdout=subprocess.DEVNULL)
        with open(hits, "w") as out:
            command = ["blastn", "-query", str(fasta), "-db", database, *BLASTN_OPTIONS]
            command += ["-num_threads", str(threads), "-outfmt", OUTPUT_FORMAT]
            subprocess.run(command, check=True, stdout=out)
        rows = read_hits(hits)
    target = write_csv(output / "blast_hits.csv", rows, HIT_COLUMNS)
    print(f"wrote {target}: {len(rows)} hits")
