"""``riboloop-bench binding``: rebuild the RNA-ligand pairs, their homology search and the released splits.

Each command writes into ``--output-dir``. ``blast`` and ``split`` read ``--data-dir`` (default
``$RIBOLOOP_RNA_LIGAND_DIR``, else the shipped tables in ``configs/binding/rna_ligand``), so the shipped tables change
only when ``--output-dir`` names that folder.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.binding.rna_ligand import data_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="riboloop-bench binding", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pairs = commands.add_parser(
        "build-pairs", help="Build pairs.csv and sequences.csv from HARIBOSS and RCSB (network)"
    )
    pairs.add_argument("--hariboss", type=Path, required=True, help="Checkout of COSBlab/HARIBOSS-data")
    pairs.add_argument("--compounds", type=Path, required=True, help="HARIBOSS compounds table (CSV)")
    pairs.add_argument("--structures", type=Path, required=True, help="Folder that caches the mmCIF files")
    blast = commands.add_parser("blast", help="All-vs-all BLASTN of the sequences into blast_hits.csv (BLAST+)")
    blast.add_argument("--threads", type=int, default=4, help="BLASTN threads (default: 4)")
    split = commands.add_parser("split", help="Write clusters.csv and the three 70/10/20 splits")
    for command, reads in ((blast, "pairs.csv"), (split, "pairs.csv and blast_hits.csv")):
        command.add_argument("--data-dir", type=Path, help=f"Folder with {reads} (default: the shipped tables)")
    for command in (pairs, blast, split):
        command.add_argument("--output-dir", type=Path, required=True, help="Folder the tables are written to")
    args = parser.parse_args(argv)
    if args.command == "build-pairs":
        from riboloop_bench.binding import hariboss

        hariboss.build(args.hariboss, args.compounds, args.structures, args.output_dir)
    elif args.command == "blast":
        from riboloop_bench.binding import blast as homology

        homology.search(data_dir(args.data_dir), args.output_dir, args.threads)
    else:
        from riboloop_bench.binding.rna_ligand import write_release

        write_release(data_dir(args.data_dir), args.output_dir)
