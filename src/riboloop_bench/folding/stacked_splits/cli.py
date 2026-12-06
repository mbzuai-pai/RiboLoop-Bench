"""``riboloop-bench splits``: build the stacked 2D splits (clan, motif) of the pooled RNA-LLM Folding data.

Steps, in order: pool, scan-rfam (each chunk), rescan-list, scan-rfam --max, blast, mmseqs, split, bpseq, bprna, motifs,
holdout, evaluate, table. If evaluate flags a test sequence, run split again with ``--links flagged_pairs.tsv``, then
holdout and evaluate, until none is flagged. Settings come from the recipe (``--config``, default
configs/folding/stacked_splits.yaml); the workflow is in docs/user/benchmarks/stacked-splits.md. The unit that trains
and tests on the splits is ``riboloop-bench folding unit --unit stacked-<level>``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.folding.stacked_splits import build
from riboloop_bench.folding.stacked_splits.constants import FOLDING_TABLES
from riboloop_bench.folding.stacked_splits.protocol import load_protocol


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="riboloop-bench splits", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest="step", required=True)

    def step(name: str, run: build.Step, help_text: str) -> argparse.ArgumentParser:
        sub = steps.add_parser(name, help=help_text)
        sub.set_defaults(run=run)
        sub.add_argument("--config", type=Path, help="Recipe (default: configs/folding/stacked_splits.yaml)")
        return sub

    pool = step("pool", build.pool, "Pooled sequences: all.fasta, all.json, source_map.tsv and the cmscan chunks")
    scan = step("scan-rfam", build.scan_rfam, "Rfam hits of one FASTA file (Infernal cmscan); one job per chunk")
    scan.add_argument("--cm", type=Path, required=True, help="Rfam.cm, indexed with cmpress")
    scan.add_argument("--fasta", type=Path, required=True, help="A chunk of `pool`, or the FASTA of `rescan-list`")
    scan.add_argument("--output-dir", type=Path, required=True, help="Receives <name>.o and <name>.tbl")
    scan.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    scan.add_argument("--max", action="store_true", help="Turn off the heuristic filters (the rescan)")

    rescan = step("rescan-list", build.rescan_list, "FASTA of the sequences for the second cmscan pass")
    rescan.add_argument("--tbl-dir", type=Path, required=True, help="Tables of the first cmscan pass")
    rescan.add_argument("--output", type=Path, required=True, help="FASTA file to write")

    blast = step("blast", build.blast_all_vs_all, "All-vs-all BLASTN table of the pooled sequences (BLAST+)")
    blast.add_argument("--fasta", type=Path, required=True, help="The all.fasta of `pool`")
    blast.add_argument("--output-dir", type=Path, required=True, help="Receives all_vs_all.tsv")
    blast.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")

    mmseqs = step("mmseqs", build.mmseqs_all_vs_all, "MMseqs2 search of the distinct pooled sequences (MMseqs2)")
    mmseqs.add_argument("--output-dir", type=Path, required=True, help="Receives mmseqs_hits.tsv")

    split = step("split", build.split, "Link the sequences and place the components in train, valid and test")
    split.add_argument("--tbl-dir", type=Path, required=True, help="All cmscan tables, including the rescan")
    split.add_argument("--blast", type=Path, required=True, help="All-vs-all BLASTN table")
    split.add_argument("--mmseqs-hits", type=Path, required=True, help="The mmseqs_hits.tsv of `mmseqs`")
    split.add_argument("--clanin", type=Path, required=True, help="Rfam.clanin")
    split.add_argument(
        "--links",
        type=Path,
        nargs="*",
        default=[],
        help="Extra links, one `query<TAB>target` per line, such as the flagged_pairs.tsv of `evaluate`",
    )
    split.add_argument("--output-dir", type=Path, required=True, help="Receives clan/membership.tsv")

    bpseq = step("bpseq", build.bpseq, "One .bpseq file per structure for bpRNA.pl")
    bprna = step("bprna", build.run_bprna, "One .st file per structure from bpRNA.pl (Perl dependencies on PERL5LIB)")
    bprna.add_argument("--bprna", type=Path, required=True, help="Path to bpRNA.pl")
    bprna.add_argument("--bpseq-dir", type=Path, required=True, help="Output of `bpseq`")
    bprna.add_argument("--output-dir", type=Path, required=True, help="Receives one <key>.st per structure")
    bprna.add_argument("--jobs", type=int, default=4, help="Parallel bpRNA.pl processes (default: 4)")

    motifs = step("motifs", build.annotate_motifs, "Loops matched to Motif Atlas groups")
    motifs.add_argument("--st-dir", type=Path, required=True, help="Output of `bprna`, one <key>.st per structure")
    motifs.add_argument("--atlas-dir", type=Path, required=True, help="HL_current.json and IL_current.json")
    motifs.add_argument("--output-dir", type=Path, required=True, help="Receives elements.tsv and structures.tsv")

    holdout = step("holdout", build.holdout, "The motif level, built from the clan level")
    holdout.add_argument(
        "--levels-dir", type=Path, required=True, help="Output of `split` (needs clan/); receives motif/"
    )
    holdout.add_argument("--budget", type=float, help="Largest share of train and valid dropped (default: recipe)")

    evaluate = step("evaluate", build.evaluate, "Leakage of both levels, in summary.json (needs mmseqs on PATH)")
    evaluate.add_argument("--levels-dir", type=Path, required=True, help="Folder with the clan and motif levels")
    evaluate.add_argument("--blast", type=Path, required=True, help="All-vs-all BLASTN table")
    evaluate.add_argument("--work-dir", type=Path, required=True, help="Scratch folder for the MMseqs2 searches")

    table = step("table", build.splits_table, "The splits table of both levels, checked (for --stacked-splits)")
    table.add_argument("--levels-dir", type=Path, required=True, help="Folder with both levels and summary.json")
    table.add_argument("--output", type=Path, required=True, help="CSV file to write")

    for sub in (pool, split, bpseq, table):
        sub.add_argument(
            "--data-dir", type=Path, required=True, help=f"Folder with the Folding tables ({', '.join(FOLDING_TABLES)})"
        )
    pool.add_argument(
        "--output-dir", type=Path, required=True, help="Receives all.fasta, all.json, source_map.tsv and chunks/"
    )
    bpseq.add_argument("--output-dir", type=Path, required=True, help="Receives one .bpseq file per structure")
    for sub in (mmseqs, rescan, split, motifs, evaluate):
        sub.add_argument("--pool-dir", type=Path, required=True, help="Output of `pool`")
    for sub in (holdout, evaluate):
        sub.add_argument("--structures", type=Path, required=True, help="The structures.tsv of `motifs`")

    args = parser.parse_args(argv)
    args.run(args, load_protocol(args.config))
    return 0
