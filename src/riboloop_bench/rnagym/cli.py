"""``riboloop-bench rnagym``: zero-shot variant-effect scoring on RNAGym, per assay or as a locked campaign.

`score` benchmarks any carded masked model quickly. A campaign scores the registry models a suite selects:
`audit` and `prepare` the inputs, `check-runtime` the models, write a `manifest`, `run` its units, `aggregate`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.common.paths import repository_root
from riboloop_bench.models.cards import add_model_arguments

CONFIGS = repository_root() / "configs" / "rnagym"
"""The shipped protocol, registry and suites."""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="riboloop-bench rnagym", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit", help="Check the pinned RNAGym checkout against the locked protocol")
    prepare = commands.add_parser("prepare", help="Stage the variant tables and write or verify their checksum lock")
    prepare.add_argument(
        "--assays-dir", type=Path, required=True, help="Directory that holds or will hold <DMS_ID>.csv"
    )
    prepare.add_argument(
        "--archive", type=Path, help="RNAGym assay archive to extract (fetched unless a verified copy is there)"
    )
    prepare.add_argument("--lock", type=Path, required=True, help="Checksum lock file of the staged tables")
    prepare.add_argument("--verify", action="store_true", help="Verify against an existing lock instead of writing it")

    score = commands.add_parser("score", help="Per-assay scores and signed Spearman of one carded masked model (GPU)")
    score.add_argument("--reference-sheet", type=Path, required=True, help="RNAGym reference_sheet_final.csv")
    score.add_argument("--assays-dir", type=Path, required=True, help="Staged <DMS_ID>.csv variant tables")
    score.add_argument("--output-dir", type=Path, required=True, help="Directory for per-assay scores and results")
    add_model_arguments(score)
    score.add_argument("--name", help="Model name in the outputs (default: the model alias)")
    score.add_argument("--nucleotide-limit", type=int, help="Window size (default: the card's context)")
    score.add_argument("--batch-size", type=int, default=64, help="Variants per forward pass (default: %(default)s)")
    score.add_argument(
        "--max-batch-tokens", type=int, help="Token budget per batch, counting the window plus two boundary tokens"
    )
    score.add_argument("--dtype", choices=("float32", "bfloat16"), help="Load dtype (default: the card's)")
    score.add_argument(
        "--strategy",
        choices=("mut-fill", "wt-fill"),
        default="mut-fill",
        help="Estimator: mask each site in the variant (mut-fill) or in the wild type (wt-fill) (default: %(default)s)",
    )
    score.add_argument(
        "--scope",
        choices=("ncrna", "all"),
        default="ncrna",
        help="Assays: the 31 non-coding ones, or all 70 (default: %(default)s)",
    )
    score.add_argument("--assay", action="append", help="Score only this assay ID within the scope (repeatable)")
    score.add_argument(
        "--limit",
        type=int,
        help="Score only the first N variants of each assay (a smoke run; use its own output directory)",
    )

    check = commands.add_parser(
        "check-runtime", help="Report the runtime and registry; --models loads models and scores one variant (GPU)"
    )
    check.add_argument("--models", nargs="+", metavar="ALIAS", help="Registry aliases to load and probe")
    batch_sizes = commands.add_parser("batch-sizes", help="Throughput per batch size, one pick per model (GPU)")
    batch_sizes.add_argument("--models", nargs="+", required=True, metavar="ALIAS", help="Registry aliases to sweep")
    batch_sizes.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        help="Batch sizes to try (default: %(default)s)",
    )
    batch_sizes.add_argument(
        "--repeats", type=int, default=3, help="Timed repeats per batch size (default: %(default)s)"
    )
    batch_sizes.add_argument(
        "--memory-fraction",
        type=float,
        default=0.6,
        help="Stop raising the batch size once peak memory exceeds this fraction of the device (default: %(default)s)",
    )
    batch_sizes.add_argument("--output", type=Path, required=True, help="Report for `run --batch-sizes`")

    manifest = commands.add_parser("manifest", help="Unit manifest and serial execution plan of a suite")
    manifest.add_argument("--suite", type=Path, required=True, help="Suite to expand into units")
    manifest.add_argument("--output", type=Path, required=True, help="Unit manifest (JSONL)")
    manifest.add_argument("--plan", type=Path, required=True, help="Serial execution plan (JSON)")
    run = commands.add_parser("run", help="Score a manifest's units one after another on one GPU")
    run.add_argument("--index", type=int, help="Run only the unit with this index (for example one array task)")
    run.add_argument("--models", nargs="+", metavar="ALIAS", help="Run only these models' units")
    run.add_argument(
        "--require-single-gpu", action="store_true", help="Refuse to run unless exactly one GPU is visible"
    )
    run.add_argument(
        "--batch-sizes", type=Path, help="Batch sizes: a `batch-sizes` report or alias-to-size JSON (speed, not scores)"
    )
    run.add_argument("--rescore", action="store_true", help="Rescore assays that already have predictions")
    aggregate = commands.add_parser("aggregate", help="Combine predictions; write metrics and the leaderboard")
    aggregate.add_argument("--output-dir", type=Path, required=True, help="Directory for the leaderboard and tables")
    aggregate.add_argument(
        "--join",
        choices=("inner", "left"),
        default="inner",
        help="Variant join: inner keeps variants every model scored, left each model's own (default: %(default)s)",
    )
    aggregate.add_argument(
        "--allow-partial", action="store_true", help="Aggregate the complete units instead of requiring every unit"
    )

    for command in (run, aggregate):
        command.add_argument("--suite", type=Path, required=True, help="The suite the manifest was written for")
        command.add_argument("--manifest", type=Path, required=True, help="Unit manifest written by `manifest`")
        command.add_argument("--assays-dir", type=Path, required=True, help="Staged <DMS_ID>.csv variant tables")
        command.add_argument(
            "--run-dir", type=Path, required=True, help="Campaign directory: unit states and predictions"
        )
    for command in (audit, prepare, batch_sizes):
        command.add_argument(
            "--protocol",
            type=Path,
            default=CONFIGS / "protocol.yaml",
            help="Locked protocol (default: configs/rnagym/protocol.yaml)",
        )
    for command in (check, batch_sizes):
        command.add_argument(
            "--registry",
            type=Path,
            default=CONFIGS / "models.yaml",
            help="Model registry (default: configs/rnagym/models.yaml)",
        )
    for command in (audit, prepare, batch_sizes, run, aggregate):
        command.add_argument(
            "--upstream",
            type=Path,
            help="Pinned RNAGym checkout (default: vendor/RNAGym; RIBOLOOP_BENCH_VENDOR moves vendor/)",
        )
    for command in (check, batch_sizes, run):
        command.add_argument("--device", help="Device (default: the single visible accelerator)")
    for command in (audit, check):
        command.add_argument("--output", type=Path, help="Also write the report to this file")
    args = parser.parse_args(argv)

    if args.command == "score":
        from riboloop_bench.rnagym import ncrna

        return ncrna.score(args)
    if args.command == "batch-sizes":
        from riboloop_bench.rnagym import throughput

        return throughput.sweep(args)
    from riboloop_bench.rnagym import pipeline  # each campaign command is the function of the same name

    return int(getattr(pipeline, args.command.replace("-", "_"))(args))
