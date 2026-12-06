"""``riboloop-bench phylobench``: build VertMito, embed with frozen models, and score against taxonomy and time."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.models.cards import add_model_arguments, card_from_args


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="riboloop-bench phylobench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    build = commands.add_parser("build-vertmito", help="Species and genes from parsed RefSeq mitogenomes")
    build.add_argument("--gbff", type=Path, required=True, help="RefSeq mitochondrion.1.genomic.gbff.gz")
    build.add_argument("--fasta", type=Path, required=True, help="RefSeq mitochondrion.1.1.genomic.fna.gz")
    build.add_argument("--taxdump", type=Path, required=True, help="Unpacked NCBI taxdump folder")
    build.add_argument("--per-genus", type=int, default=3, help="Species kept per genus (default: 3)")
    date = commands.add_parser("date-clock", help="TimeTree node ages for the clock panel (needs network)")
    date.add_argument(
        "--panel", choices=["clock", "clock_dev"], default="clock", help="Panel to date; clock_dev also draws it"
    )
    quartets = commands.add_parser("quartets", help="Resolved NCBI quartets for the dev and test splits")
    quartets.add_argument("--per-stratum", type=int, default=5000, help="Quartets per depth stratum (default: 5000)")
    extract = commands.add_parser("extract", help="Mean-pooled frozen embeddings (needs a GPU)")
    add_model_arguments(extract)
    extract.add_argument("--name", help="Output name (default: the alias, plus -untrained with --untrained)")
    extract.add_argument(
        "--untrained", action="store_true", help="Same architecture, seeded random weights (masked_lm cards only)"
    )
    extract.add_argument("--layers", action="store_true", help="Also store per-block means (RiboLoop models)")
    extract.add_argument(
        "--segments", type=int, default=8, help="Also store S relative-position segment means (0: none)"
    )
    extract.add_argument("--genes", nargs="*", help="Restrict to these RNA families")
    extract.add_argument("--batch-size", type=int, default=64, help="Sequences per forward pass (default: 64)")
    extract.add_argument("--max-batch-tokens", type=int, default=32768, help="Token budget per batch (default: 32768)")
    score = commands.add_parser("evaluate", help="Dev readout selection, test scores, clock and clade recovery")
    score.add_argument("--models", nargs="+", required=True, help="Embedding names (the extract --name)")
    score.add_argument("--workers", type=int, default=6, help="Models scored in parallel (default: 6)")
    score.add_argument("--skip-kmer", action="store_true", help="Leave out the k-mer baseline (scored elsewhere)")
    score.add_argument("--segments", type=int, default=8, help="Segment count of the segment readout (0: means only)")
    timing = commands.add_parser("clock", help="Clock readout chosen on the dev clock panel, scored on test")
    timing.add_argument("--models", nargs="+", required=True, help="Embedding names (the extract --name)")
    timing.add_argument("--workers", type=int, default=6, help="Models scored in parallel (default: 6)")
    timing.add_argument("--segments", type=int, default=8, help="Segment count of the segment readout (0: means only)")
    export = commands.add_parser("export", help="The small tables that summary figures need")
    export.add_argument("--evaluations", type=Path, nargs="+", required=True, help="Output folders of evaluate")
    export.add_argument(
        "--trees",
        nargs="+",
        required=True,
        help="Models whose clock-panel distance matrices to copy (for tree and clock plots)",
    )
    export.add_argument("--clock", type=Path, required=True, help="Output folder of clock (dev-chosen clock readouts)")
    for command in (build, date, quartets, extract, score, timing, export):
        command.add_argument("--data-dir", type=Path, required=True, help="VertMito folder (species.tsv, ...)")
    for command in (extract, score, timing):
        command.add_argument("--run-dir", type=Path, required=True, help="Folder of embeddings/<name>.npz from extract")
    for command in (score, timing, export):
        command.add_argument("--output-dir", type=Path, required=True, help="Folder for the tables")
    for command in (score, timing):
        command.add_argument("--quartets", type=Path, help="Folder with quartets_{dev,test}.tsv (default: --data-dir)")
    for command in (build, quartets, extract):
        command.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args(argv)
    if getattr(args, "quartets", False) is None:
        args.quartets = args.data_dir
    if args.command == "build-vertmito":
        from riboloop_bench.phylobench import mito, vertmito

        genes = args.data_dir / "genes.tsv.gz"
        mito.parse_refseq_mito(args.gbff, args.fasta, genes)
        vertmito.build(genes, args.taxdump, args.data_dir, per_genus=args.per_genus, seed=args.seed)
    elif args.command == "date-clock":
        from riboloop_bench.phylobench import vertmito

        if args.panel == "clock_dev":
            vertmito.add_dev_clock_panel(args.data_dir)
        vertmito.date_clock_panel(args.data_dir, column=args.panel)
    elif args.command == "quartets":
        import pandas as pd

        from riboloop_bench.phylobench.evaluate import quartets_for

        species = pd.read_csv(args.data_dir / "species.tsv", sep="\t", index_col="species_id")
        for split in ("dev", "test"):
            table = quartets_for(species, split, args.per_stratum, args.seed)
            table.to_csv(args.data_dir / f"quartets_{split}.tsv", sep="\t", index=False)
            print(split, table.stratum.value_counts().to_dict(), flush=True)
    elif args.command == "extract":
        from riboloop_bench.models import load_model
        from riboloop_bench.phylobench.embed import extract as run_extract

        card = card_from_args(args)
        adapter = load_model(card, path=args.model_path, device="cuda", untrained=args.untrained, seed=args.seed)
        run_extract(
            args.data_dir / "sequences.tsv.gz",
            args.run_dir / "embeddings" / f"{args.name or card.alias + ('-untrained' if args.untrained else '')}.npz",
            adapter,
            limit=card.nucleotide_limit,
            families=args.genes,
            batch_size=args.batch_size,
            max_tokens=args.max_batch_tokens,
            layers=args.layers,
            segments=args.segments,
        )
    else:  # the pipeline function of the same name
        from riboloop_bench.phylobench import pipeline

        getattr(pipeline, args.command)(args)
