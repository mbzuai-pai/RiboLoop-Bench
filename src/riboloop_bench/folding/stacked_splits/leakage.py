"""Overlap of the test sequences with the train and valid sequences, which the predictor trains on.

Yardsticks: ``mmseqs`` (a hit with identity and coverage above the thresholds), ``blast`` (any BLASTN hit), ``family``
and ``clan`` (also present in train), ``motif`` (a Motif Atlas group absent from train) and ``motif_all`` (every group
absent from train).
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

SEARCH_COLUMNS = ["query", "target", "fident", "alnlen", "qlen", "tlen", "qcov", "tcov", "evalue", "bits"]
PARTITION_NAMES = ("train_set", "valid_set", "test_set")


def read_membership(path: Path) -> list[dict[str, str]]:
    """Read a membership TSV."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_blast_neighbors(path: Path) -> dict[str, set[str]]:
    """Return the BLASTN subjects of every query, without self hits."""
    neighbors: dict[str, set[str]] = {}
    with open(path) as handle:
        for line in handle:
            query, subject = line.split("\t", 2)[:2]
            if query != subject:
                neighbors.setdefault(query, set()).add(subject)
    return neighbors


def write_fasta(sequences: dict[str, str], keys: set[str], path: Path) -> None:
    """Write the ``keys`` in sorted order, with ``U`` read as ``T``."""
    with open(path, "w") as handle:
        for key in sorted(keys):
            handle.write(f">{key}\n{sequences[key].upper().replace('U', 'T')}\n")


def search(
    query: Path,
    target: Path,
    output: Path,
    work_dir: Path,
    *,
    sensitivity: float,
    kmer: int,
    max_seqs: int,
    threads: int,
) -> None:
    """Search ``query`` against ``target`` with MMseqs2, leaving the search open: the thresholds come afterwards.

    ``-k`` is small because short RNAs have almost nothing to seed a 15-mer prefilter.
    """
    command = [
        "mmseqs", "easy-search", str(query), str(target), str(output), str(work_dir / "tmp"),
        "--search-type", "3", "-s", str(sensitivity), "--min-seq-id", "0", "--cov-mode", "0", "-c", "0",
        "-e", "10000", "-k", str(kmer), "--max-seqs", str(max_seqs), "--threads", str(threads),
        "--format-output", ",".join(SEARCH_COLUMNS),
    ]  # fmt: skip
    output.unlink(missing_ok=True)  # never read the hits of an earlier run
    shutil.rmtree(work_dir / "tmp", ignore_errors=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode or not output.exists():
        raise RuntimeError(f"mmseqs failed in {work_dir}:\n{result.stderr[-800:]}")


def read_hits(path: Path, min_identity: float, min_coverage: float) -> list[tuple[str, str]]:
    """Return the query-target pairs of a search table with identity and both coverages at the thresholds."""
    identity, query_coverage, target_coverage = (SEARCH_COLUMNS.index(name) for name in ("fident", "qcov", "tcov"))
    pairs = []
    with open(path) as handle:
        for line in handle:
            fields = line.split("\t")
            if (
                fields[0] != fields[1]
                and float(fields[identity]) >= min_identity
                and float(fields[query_coverage]) >= min_coverage
                and float(fields[target_coverage]) >= min_coverage
            ):
                pairs.append((fields[0], fields[1]))
    return pairs


def flagged_pairs(
    sequences: dict[str, str],
    train: set[str],
    queries: set[str],
    work_dir: Path,
    *,
    min_identity: float,
    min_coverage: float,
    **settings: Any,
) -> list[tuple[str, str]]:
    """Return the (query, train) pairs with a hit at the thresholds; a query in a pair is flagged."""
    work_dir.mkdir(parents=True, exist_ok=True)
    write_fasta(sequences, train, work_dir / "train.fa")
    write_fasta(sequences, queries, work_dir / "query.fa")
    search(work_dir / "query.fa", work_dir / "train.fa", work_dir / "hits.tsv", work_dir, **settings)
    return read_hits(work_dir / "hits.tsv", min_identity, min_coverage)


def yardsticks(
    rows: list[dict[str, str]],
    reference: set[str],
    keys: set[str],
    *,
    neighbors: dict[str, set[str]],
    motif_of: dict[str, set[str]],
    flagged: set[str],
) -> dict[str, Any]:
    """Return the six yardsticks of ``keys`` against the ``reference`` sequences."""
    family = {row["key"]: row["rfam_id"] for row in rows if row["rfam_id"]}
    clan = {row["key"]: row["clan"] for row in rows if row["clan"]}
    family_ref = {family[key] for key in reference if key in family}
    clan_ref = {clan[key] for key in reference if key in clan}
    motif_ref: set[str] = set().union(*(motif_of.get(key, set()) for key in reference))
    n = len(keys)
    return {
        "n": n,
        "mmseqs": len(keys & flagged) / n,
        "blast": sum(1 for key in keys if neighbors.get(key, set()) & reference) / n,
        "family": sum(1 for key in keys if key in family and family[key] in family_ref) / n,
        "clan": sum(1 for key in keys if key in clan and clan[key] in clan_ref) / n,
        "motif": sum(1 for key in keys if motif_of.get(key, set()) - motif_ref) / n,
        "motif_all": sum(1 for key in keys if motif_of.get(key) and not motif_of[key] & motif_ref) / n,
    }


def summarize(
    levels: dict[str, list[dict[str, str]]],
    *,
    sequences: dict[str, str],
    neighbors: dict[str, set[str]],
    motif_of: dict[str, set[str]],
    work_dir: Path,
    **settings: Any,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Measure test against train and valid, and valid against train, at every level; return summary and pairs.

    The first level holds the full train and valid sets and is searched once; at the other levels a pair counts if
    its target is still in train or valid. ``settings`` are the MMseqs2 options of ``flagged_pairs``.
    """
    part = {
        level: {name: {row["key"] for row in rows if row["split"] == name} for name in PARTITION_NAMES}
        for level, rows in levels.items()
    }
    full = part[next(iter(levels))]
    pairs = {
        "test": flagged_pairs(
            sequences, full["train_set"] | full["valid_set"], full["test_set"], work_dir / "test", **settings
        ),
        "valid": flagged_pairs(sequences, full["train_set"], full["valid_set"], work_dir / "valid", **settings),
    }
    results: dict[str, Any] = {}
    for level, rows in levels.items():
        held_in = part[level]["train_set"] | part[level]["valid_set"]
        references = {
            "test": (held_in, part[level]["test_set"]),
            "valid": (part[level]["train_set"], part[level]["valid_set"]),
        }
        results[level] = {
            name: yardsticks(
                rows,
                reference,
                keys,
                neighbors=neighbors,
                motif_of=motif_of,
                flagged={query for query, target in pairs[name] if query in keys and target in reference},
            )
            for name, (reference, keys) in references.items()
        }
    sizes = {level: {name: len(keys) for name, keys in names.items()} for level, names in part.items()}
    return {"sizes": sizes, "results": results}, sorted(set(pairs["test"]) | set(pairs["valid"]))


def write_summary(summary: dict[str, Any], path: Path) -> None:
    """Write the summary as indented JSON."""
    with open(path, "w") as handle:
        json.dump(summary, handle, indent=1)
