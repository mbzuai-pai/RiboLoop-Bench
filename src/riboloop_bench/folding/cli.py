"""``riboloop-bench folding``: fetch the upstream benchmark, embed the inputs, train and test the heads, and score them.

The heads read ``<upstream>/data/embeddings/<name>_<dataset>.h5``, which ``extract`` writes for any carded model.
Every command that runs a model or trains a head refuses to run without a GPU unless given ``--no-require-gpu``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.folding.config import MODELS, STACKED_UNITS, TRACKS, UNITS, load_config, training_defaults
from riboloop_bench.models.cards import add_model_arguments, card_from_args


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riboloop-bench folding", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    fetch = commands.add_parser("fetch", help="Clone the upstream at its pinned commit and apply our patches")
    fetch.add_argument("--verify", action="store_true", help="Only verify the checkout; fail if it is not ready")

    extract = commands.add_parser("extract", help="Embeddings of any carded model")
    add_model_arguments(extract)
    extract.add_argument("--batch-size", type=int, default=8, help="Sequences per forward pass (default: 8)")
    extract.add_argument(
        "--precision",
        choices=("bfloat16", "float32"),
        default="float32",
        help="Compute precision (default: float32; ERNIE-RNA and HydraRNA need bfloat16)",
    )
    extract.add_argument("--limit", type=int, help="Embed only the first LIMIT rows (use another --output)")
    extract.add_argument("--input", type=Path, required=True, help="Folding dataset CSV (id, sequence)")
    extract.add_argument("--output", type=Path, required=True, help="HDF5 file to create or extend")
    verify = commands.add_parser("verify", help="Check a complete embedding file without loading a model")
    verify.add_argument("--input", type=Path, required=True, help="Folding dataset CSV (id, sequence)")
    verify.add_argument("--embeddings", type=Path, required=True, help="HDF5 embedding file")
    verify.add_argument("--hidden-size", type=int, required=True, help="Expected embedding width")

    unit = commands.add_parser("unit", help="Train and test one head (defaults from the registry)")
    unit.add_argument("--model", required=True, help="Embedding name: files are <model>_<dataset>.h5")
    unit.add_argument("--unit", required=True, choices=[*UNITS, *STACKED_UNITS], help="Head to train and test")
    unit.add_argument("--fold", help="ArchiveII fold (0-4) or held-out family")
    unit.add_argument("--batch-size", type=int, help="Batch size of the head (default: registry)")
    unit.add_argument("--epochs", type=int, help="Training epochs (default: registry)")
    unit.add_argument("--learning-rate", type=float, help="Initial Adam learning rate (default: registry)")
    unit.add_argument("--seed", type=int, help="Training seed (default: registry)")
    campaign = commands.add_parser("campaign", help="Train and test the units of one task of a cost-balanced schedule")
    campaign.add_argument("--num-tasks", type=int, required=True, help="Tasks the units are spread over")

    summarize = commands.add_parser("summarize", help="Strict per-RNA F1 merged into the paper's leaderboards")
    summarize.add_argument("--output-dir", type=Path, required=True, help="Folder for the score and leaderboard CSVs")

    for command in (extract, unit, campaign):
        command.add_argument(
            "--require-gpu",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Refuse to run without a GPU (default); --no-require-gpu falls back to CPU",
        )
    for command in (campaign,):
        command.add_argument("--task-index", type=int, required=True, help="This task, from 0")
        command.add_argument("--dry-run", action="store_true", help="Only print what the task would run")
    for command in (campaign, summarize):
        command.add_argument("--models", nargs="+", default=list(MODELS), help="Embedding names")
    for command in (campaign, summarize):
        command.add_argument("--tracks", choices=TRACKS, default="standard", help="Units (default: standard)")
    for command in (unit, campaign, summarize):
        command.add_argument("--run-dir", type=Path, required=True, help="Campaign folder: <run-dir>/<model>/<unit>/")
    for command in (unit, campaign):
        command.add_argument(
            "--stacked-splits",
            type=Path,
            help="Splits table of the stacked units "
            "(default: $RIBOLOOP_STACKED_SPLITS, else configs/folding/stacked_splits_data/splits.csv)",
        )
    for command in (unit, campaign):
        command.add_argument("--config", type=Path, help="Registry (default: configs/folding/benchmark.yaml)")
    for command in (fetch, unit, campaign, summarize):
        command.add_argument("--upstream", type=Path, help="Upstream checkout (default: $RIBOLOOP_FOLDING_UPSTREAM)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "fetch":
        from riboloop_bench.folding.upstream import UpstreamError, UpstreamNotFoundError, fetch_upstream

        try:
            fetch_upstream(args.upstream, verify=args.verify)
        except (UpstreamError, UpstreamNotFoundError) as error:
            raise SystemExit(f"riboloop-bench folding fetch: {error}") from error
    elif args.command == "extract":
        from riboloop_bench.folding.adapter_embeddings import extract_adapter_embeddings

        extract_adapter_embeddings(
            card_from_args(args),
            args.input,
            args.output,
            model_path=args.model_path,
            batch_size=args.batch_size,
            limit=args.limit,
            precision=args.precision,
            require_gpu=args.require_gpu,
        )
    elif args.command == "verify":
        import h5py
        import pandas as pd

        from riboloop_bench.folding.embedding_io import verify_embeddings

        data = pd.read_csv(args.input, usecols=["id", "sequence"], dtype={"id": str})
        with h5py.File(args.embeddings, "r") as handle:
            verify_embeddings(handle, data, args.hidden_size, complete=True)
        print(f"verified={args.embeddings} sequences={len(data)} width={args.hidden_size}")
    elif args.command == "unit":
        from riboloop_bench.folding import units

        training = training_defaults(load_config(args.config))
        given = {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
        }
        settings = {key: training[key] if value is None else value for key, value in given.items()}
        units.run_unit(
            args.model,
            args.unit,
            args.fold,
            args.run_dir,
            **settings,
            require_gpu=args.require_gpu,
            upstream=args.upstream,
            stacked_splits=args.stacked_splits,
        )
    elif args.command == "campaign":
        from riboloop_bench.folding import campaign

        campaign.run_task(
            args.task_index,
            args.num_tasks,
            args.run_dir,
            models=args.models,
            tracks=args.tracks,
            stacked_splits=args.stacked_splits,
            require_gpu=args.require_gpu,
            upstream=args.upstream,
            config_file=args.config,
            dry_run=args.dry_run,
        )
    elif args.command == "summarize":
        from riboloop_bench.folding import summarize

        if args.tracks in ("standard", "all"):
            leaderboard = summarize.summarize(args.run_dir, args.output_dir, args.models, upstream=args.upstream)
            print(leaderboard[leaderboard.source == "this run"].to_string(index=False))
        if args.tracks in ("stacked", "all"):
            print(summarize.summarize_stacked(args.run_dir, args.output_dir, args.models).to_string(index=False))
    return 0
