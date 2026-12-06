"""The steps that build the stacked splits, one function per ``riboloop-bench splits`` command.

In order: pool, scan-rfam (per chunk), rescan-list, scan-rfam ``--max``, blast, mmseqs, split, bpseq, bprna, motifs,
holdout, evaluate, table. If ``evaluate`` flags a test sequence, rerun ``split --links flagged_pairs.tsv`` and the
steps after it until none is flagged. Each step takes the parsed command line and the recipe
(``configs/folding/stacked_splits.yaml``); ``scan-rfam``, ``blast``, ``mmseqs`` and ``bprna`` run Infernal, BLAST+,
MMseqs2 and ``bpRNA.pl``. The workflow is in ``docs/user/benchmarks/stacked-splits.md``.
"""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from riboloop_bench.folding.stacked_splits import components, leakage, motifs, partition, pooling, rfam
from riboloop_bench.folding.stacked_splits.constants import LEVELS

#: Columns of the all-vs-all BLASTN table (``-outfmt 6``).
BLAST_COLUMNS = "qseqid sseqid pident length qlen slen evalue bitscore"

Step = Callable[[argparse.Namespace, dict[str, Any]], None]
"""A build step: the parsed command line and the recipe."""


def pool(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    records = pooling.read_pool(args.data_dir)
    pooling.write_pool_inputs(records, args.output_dir, chunks=protocol["pool"]["cmscan_chunks"])
    print(f"Wrote {len(records)} sequences and {protocol['pool']['cmscan_chunks']} chunks to {args.output_dir}")


def scan_rfam(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    """``cmscan`` one FASTA file against Rfam into ``<output-dir>/<name>.o`` and ``<output-dir>/<name>.tbl``."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output, table = (args.output_dir / f"{args.fasta.stem}{suffix}" for suffix in (".o", ".tbl"))
    options = ["--max"] if args.max else []
    command = ["cmscan", *options, "--cpu", str(args.threads), "-o", str(output), "--tblout", str(table)]
    subprocess.run([*command, str(args.cm), str(args.fasta)], check=True)


def rescan_list(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    settings = protocol["rfam"]["rescan"]
    sequences = pooling.read_fasta(args.pool_dir / "all.fasta")
    names = rfam.sequences_to_rescan(
        sequences, args.tbl_dir, evalue=settings["evalue"], max_length=settings["max_length"]
    )
    with open(args.output, "w") as handle:
        for name in names:
            handle.write(f">{name}\n{sequences[name]}\n")
    print(f"Wrote {len(names)} sequences to {args.output}")


def blast_all_vs_all(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    """Plus-strand BLASTN of the pooled sequences against themselves into ``<output-dir>/all_vs_all.tsv``.

    The E-value cutoff and the hit limit per query come from the recipe (``blast``).
    """
    settings = protocol["blast"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    database, table = str(args.output_dir / "all"), args.output_dir / "all_vs_all.tsv"
    makeblastdb = ["makeblastdb", "-in", str(args.fasta), "-dbtype", "nucl", "-out", database]
    subprocess.run(makeblastdb, check=True, stdout=subprocess.DEVNULL)
    search = [
        "blastn", "-task", "blastn", "-query", str(args.fasta), "-db", database, "-evalue", str(settings["evalue"]),
        "-strand", "plus", "-max_target_seqs", str(settings["max_target_seqs"]), "-num_threads", str(args.threads),
        "-outfmt", f"6 {BLAST_COLUMNS}",
    ]  # fmt: skip
    with open(table, "w") as handle:
        subprocess.run(search, check=True, stdout=handle)
    with open(table) as handle:
        print(f"{sum(1 for _ in handle)} hits in {table}")


def mmseqs_all_vs_all(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    """MMseqs2 search of every distinct pooled sequence against all others into ``<output-dir>/mmseqs_hits.tsv``.

    The search is left open and the identity and coverage of the recipe (``mmseqs``) apply afterwards, in ``split``.
    """
    settings = protocol["mmseqs"]
    sequences = pooling.read_fasta(args.pool_dir / "all.fasta")
    distinct = set(components.sequence_groups(sequences).values())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    leakage.write_fasta(sequences, distinct, args.output_dir / "distinct.fa")
    leakage.search(
        args.output_dir / "distinct.fa",
        args.output_dir / "distinct.fa",
        args.output_dir / "mmseqs_hits.tsv",
        args.output_dir,
        sensitivity=settings["sensitivity"],
        kmer=settings["kmer"],
        max_seqs=settings["max_seqs"],
        threads=settings["threads"],
    )
    print(f"Wrote {args.output_dir / 'mmseqs_hits.tsv'} for {len(distinct)} distinct sequences")


def split(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    """Link the sequences by BLASTN, the MMseqs2 criterion, Rfam family, clan and ``--links``; place the components."""
    rfam_settings, ratios, mmseqs = protocol["rfam"], protocol["split"], protocol["mmseqs"]
    groups = components.sequence_groups(pooling.read_fasta(args.pool_dir / "all.fasta"))
    links = components.blast_links(args.blast, protocol["blast"]["min_coverage"])
    links += leakage.read_hits(args.mmseqs_hits, mmseqs["min_identity"], mmseqs["min_coverage"])
    for path in args.links:
        links += components.read_links(path)
    found = components.build_components(
        groups,
        links=links,
        tbl_dir=args.tbl_dir,
        clanin=args.clanin,
        family_evalue=rfam_settings["family_evalue"],
        attach_evalue=rfam_settings["attach_evalue"],
    )
    split_of = partition.assign(found, ratios["train_ratio"], ratios["valid_ratio"])
    count = partition.write_membership(
        args.output_dir / "clan" / "membership.tsv",
        found,
        split_of,
        tbl_dir=args.tbl_dir,
        clanin=args.clanin,
        data_dir=args.data_dir,
        evalue=rfam_settings["membership_evalue"],
    )
    sizes = {name: sum(1 for value in split_of.values() if value == name) for name in leakage.PARTITION_NAMES}
    print(f"{len(found)} components, {count} sequences, {len(links)} links, sequences per partition {sizes}")


def bpseq(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    stats = motifs.write_bpseq(pooling.read_pool(args.data_dir), args.output_dir)
    print("Structures written and pairs dropped (self, out of range or repeated base):", stats)


def run_bprna(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    """Run ``bpRNA.pl`` on every ``.bpseq`` file, ``--jobs`` at a time, from ``<output-dir>``.

    ``bpRNA.pl`` writes ``<key>.st`` into its working directory; its errors go to ``<output-dir>.errors.log``.

    Raises:
        RuntimeError: If any run failed (after all of them have run).
    """
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out, script = args.output_dir.resolve(), str(args.bprna.resolve())
    files = sorted(args.bpseq_dir.resolve().rglob("*.bpseq"))
    log = out.with_name(f"{out.name}.errors.log")
    with open(log, "a") as errors, ThreadPoolExecutor(args.jobs) as executor:
        codes = list(executor.map(lambda path: subprocess.call(["perl", script, path], cwd=out, stderr=errors), files))
    failed = sum(code != 0 for code in codes)
    if failed:
        raise RuntimeError(f"bpRNA.pl failed on {failed} of {len(files)} files; see {log}")
    print(f"{sum(1 for _ in out.rglob('*.st'))} .st files in {args.output_dir}")


def annotate_motifs(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    keys, datasets = [], {}
    with open(args.pool_dir / "source_map.tsv") as handle:
        next(handle)
        for line in handle:
            key, dataset, _, _ = line.rstrip("\n").split("\t")
            keys.append(key)
            datasets[key] = dataset
    args.output_dir.mkdir(parents=True, exist_ok=True)
    motifs.annotate_structures(
        args.st_dir,
        args.atlas_dir,
        sorted(keys),
        datasets,
        args.output_dir / "elements.tsv",
        args.output_dir / "structures.tsv",
    )
    print(f"Wrote {args.output_dir / 'elements.tsv'} and {args.output_dir / 'structures.tsv'}")


def holdout(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    budget = args.budget if args.budget is not None else protocol["motif"]["train_budget"]
    clan = leakage.read_membership(args.levels_dir / "clan" / "membership.tsv")
    result = motifs.choose_holdout(
        {row["key"]: row["split"] for row in clan}, motifs.read_structure_motifs(args.structures), budget
    )
    motifs.write_motif_level(args.levels_dir / "clan" / "membership.tsv", result, args.levels_dir / "motif")
    print(
        f"Held out {len(result.groups)} groups ({budget:.0%} budget): {len(result.dropped)} of {result.train} "
        f"train and valid structures dropped, {len(result.covered)} of {result.test} test structures "
        "carry an unseen motif"
    )


def evaluate(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    settings = protocol["mmseqs"]
    summary, pairs = leakage.summarize(
        {level: leakage.read_membership(args.levels_dir / level / "membership.tsv") for level in LEVELS},
        sequences=pooling.read_fasta(args.pool_dir / "all.fasta"),
        neighbors=leakage.read_blast_neighbors(args.blast),
        motif_of=motifs.read_structure_motifs(args.structures),
        work_dir=args.work_dir,
        min_identity=settings["min_identity"],
        min_coverage=settings["min_coverage"],
        sensitivity=settings["sensitivity"],
        kmer=settings["kmer"],
        max_seqs=settings["max_seqs"],
        threads=settings["threads"],
    )
    leakage.write_summary(summary, args.levels_dir / "summary.json")
    with open(args.levels_dir / "flagged_pairs.tsv", "w") as handle:
        handle.writelines(f"{query}\t{target}\n" for query, target in pairs)
    flagged = len({query for query, _ in pairs})
    print(f"Wrote {args.levels_dir / 'summary.json'}; {flagged} flagged sequences, pairs in flagged_pairs.tsv")


def splits_table(args: argparse.Namespace, protocol: dict[str, Any]) -> None:
    from riboloop_bench.folding.stacked_splits import table  # pandas, needed by this step only

    frame = table.build_table(table.read_levels(args.levels_dir), args.data_dir)
    table.check_table(frame, table.read_summary(args.levels_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(
        f"Wrote {args.output}: {len(frame)} sequences; the motif level is the clan level with held-out motifs dropped"
    )
