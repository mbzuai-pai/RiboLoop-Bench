"""``riboloop-bench rnascope``: train RNA-Scope's released heads on frozen model embeddings.

Every RNA of a task is embedded once into a cache file, and the released MLP, CNN or ResNet head trains from the cache.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from riboloop_bench.common.paths import repository_root
from riboloop_bench.models.cards import add_model_arguments, card_from_args
from riboloop_bench.rnascope.paths import OFFICIAL_DATA, upstream_root
from riboloop_bench.rnascope.tasks import CONTEXT, EPOCHS, TASKS

TASK_INDICES = range(len(TASKS))
HEADS = ("MLP", "CNN", "ResNet")

Handler = Callable[[argparse.Namespace], int | None]
"""A command: it returns its exit code, or None for success."""


def _print(payload: object) -> None:
    print(json.dumps(payload, sort_keys=True))


def _upstream(args: argparse.Namespace) -> Path:
    return args.upstream or upstream_root()


# Setup ------------------------------------------------------------------------------------------------------


def audit(args: argparse.Namespace) -> None:
    from riboloop_bench.common.io import write_json_atomic
    from riboloop_bench.rnascope.upstream.registry import RNAScopeRegistry

    payload = RNAScopeRegistry(_upstream(args)).audit()
    if args.output:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def prepare(args: argparse.Namespace) -> None:
    from riboloop_bench.rnascope import data
    from riboloop_bench.rnascope.upstream.registry import RNAScopeRegistry

    snapshot = RNAScopeRegistry(_upstream(args)).snapshot_id()
    if args.verify:
        payload = data.verify_data_view(
            view=args.data_dir, manifest_path=args.dataset_manifest, upstream_snapshot=snapshot
        )
    elif args.source is None:
        raise SystemExit("--source is required unless --verify is used")
    else:
        payload = data.prepare_data_view(
            source=args.source,
            view=args.data_dir,
            manifest_path=args.dataset_manifest,
            upstream_root=_upstream(args),
            upstream_snapshot=snapshot,
        )
    data.verify_expected_metadata(payload=payload, metadata_path=args.expected_metadata, archive=args.archive)
    _print({key: payload[key] for key in ("dataset_checksum", "file_count", "total_bytes")})


def check_runtime(args: argparse.Namespace) -> None:
    from riboloop_bench.rnascope.runtime import validate_accelerator

    result = validate_accelerator(require_rocm=args.require_rocm, require_single_gpu=args.require_single_gpu)
    print(json.dumps(result, indent=2, sort_keys=True))


# Cached heads -----------------------------------------------------------------------------------------------


def cache_pooled(args: argparse.Namespace) -> None:
    from riboloop_bench.rnascope.pooled import build_pooled_cache

    build_pooled_cache(
        card_from_args(args),
        model_path=args.model_path,
        data_root=args.data_dir,
        output=args.output,
        upstream=_upstream(args),
        task_indices=args.task_indices,
        max_length=args.nucleotide_limit,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        pilot_steps=args.pilot_steps,
    )


def cache_tokens(args: argparse.Namespace) -> None:
    from riboloop_bench.rnascope.tokens import build_token_cache

    build_token_cache(
        card_from_args(args),
        model_path=args.model_path,
        data_root=args.data_dir,
        output=args.output,
        pooled_reference=args.pooled_reference,
        task_index=args.task_index,
        max_length=args.nucleotide_limit,
    )


def run_cached(args: argparse.Namespace) -> None:
    from riboloop_bench.rnascope.cached_training import run_cached as run

    run(
        args.cache.resolve(),
        args.data_dir.resolve(),
        _upstream(args).resolve(),
        args.output_dir.resolve(),
        args.model,
        args.task_index,
        args.seed,
        args.epochs,
        args.head,
    )


def run_cached_pool(args: argparse.Namespace) -> None:
    from riboloop_bench.rnascope.cached_training import run_cached_pool as run

    run(
        cache_roots=args.cache_dir,
        data_root=args.data_dir,
        upstream=_upstream(args),
        run_root=args.run_dir,
        models=args.models,
        task_indices=args.task_indices,
        per_gpu=args.per_gpu,
        threads=args.threads,
        epochs=args.epochs,
        seed=args.seed,
    )


def aggregate_cached(args: argparse.Namespace) -> None:
    from riboloop_bench.rnascope.cached_training import aggregate_cached as aggregate

    aggregate(
        run_root=args.run_dir,
        data_root=args.data_dir,
        models=args.models,
        task_indices=args.task_indices,
        seed=args.seed,
        head=args.head,
        epochs=args.epochs,
    )


# Parser -----------------------------------------------------------------------------------------------------

COMMANDS: dict[str, tuple[Handler, str]] = {
    "audit": (audit, "Print the task registry derived from the fetched RNA-Scope source"),
    "prepare": (prepare, "Check the official data and create a checksum-pinned symlink view"),
    "check-runtime": (check_runtime, "Report the PyTorch build and visible GPUs; fail if a condition is not met"),
    "cache-pooled": (cache_pooled, "Mean-pooled frozen states of one model, then a timing pilot of the MLP (GPU)"),
    "cache-tokens": (cache_tokens, "Per-nucleotide frozen states of one task, for CNN and ResNet heads (GPU)"),
    "run-cached": (run_cached, "Train one released head on one task from a cache (one GPU)"),
    "run-cached-pool": (run_cached_pool, "run-cached for every model and task, several units per GPU"),
    "aggregate-cached": (
        aggregate_cached,
        "Verify the run-cached units in <run-dir>/outputs/ and write <run-dir>/summary/metrics.csv",
    ),
}
"""Every command: its handler and help line."""

OptionGroup = Callable[[argparse.ArgumentParser], object]
"""Adds one or more options to a command's parser, like ``add_model_arguments``."""


def _option(*flags: str, **settings: Any) -> OptionGroup:
    return lambda parser: parser.add_argument(*flags, **settings)


# Options shared by several commands
UPSTREAM = _option(
    "--upstream", type=Path, help="Fetched RNA-Scope source (default: $RIBOLOOP_RNASCOPE_UPSTREAM or vendor/)"
)
DATA = _option("--data-dir", type=Path, required=True, help="The prepared data view")
TASK = _option(
    "--task-index", type=int, choices=TASK_INDICES, required=True, metavar="{0..30}", help="Data file (Tasks table)"
)
FIRST_TASKS = _option(
    "--task-indices",
    nargs="+",
    type=int,
    choices=TASK_INDICES,
    default=list(range(6)),
    metavar="I",
    help="Data files (Tasks table; default: 0-5)",
)
CACHES = _option(
    "--cache-dir",
    type=Path,
    nargs="+",
    required=True,
    help="Folders searched in order for a pooled cache of the task: <model>/task-<i>.h5, then <model>.h5",
)
MODELS = _option("--models", nargs="+", required=True, help="Card aliases the caches were built with")
NUCLEOTIDE_LIMIT = _option(
    "--nucleotide-limit",
    type=int,
    default=CONTEXT,
    help="Crop inputs to this many nucleotides, at most the card's limit (default: %(default)s)",
)
SEED = _option("--seed", type=int, default=42, help="Training seed (default: %(default)s)")
EPOCHS_LIMIT = _option("--epochs", type=int, default=EPOCHS, help="Epoch limit (default: %(default)s)")
HEAD = _option("--head", choices=HEADS, default="MLP", help="Released RNA-Scope head (default: %(default)s)")
PER_GPU = _option("--per-gpu", type=int, default=4, help="Units run at once on each GPU (default: %(default)s)")
RUN = _option("--run-dir", type=Path, required=True, help="Run directory that holds the units and tables")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riboloop-bench rnascope", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    def command(name: str, *shared: OptionGroup) -> argparse.ArgumentParser:
        text = COMMANDS[name][1]
        sub = commands.add_parser(name, help=text, description=text)
        for add in shared:
            add(sub)
        return sub

    # Setup
    command("audit", UPSTREAM).add_argument("--output", type=Path, help="JSON file to write (default: print)")
    sub = command("prepare", UPSTREAM)
    sub.add_argument("--source", type=Path, help="The extracted dataset archive")
    sub.add_argument("--data-dir", type=Path, required=True, help="The data view to create (or check with --verify)")
    sub.add_argument(
        "--dataset-manifest", type=Path, required=True, help="Dataset manifest to write (or read with --verify)"
    )
    sub.add_argument(
        "--expected-metadata",
        type=Path,
        default=repository_root() / OFFICIAL_DATA,
        help=f"Recorded sizes and checksums of the official data (default: {OFFICIAL_DATA})",
    )
    sub.add_argument("--archive", type=Path, help="Also check the dataset archive's size and checksum")
    sub.add_argument("--verify", action="store_true", help="Re-check an existing view against its manifest")
    sub = command("check-runtime")
    sub.add_argument(
        "--require-rocm", action="store_true", default=None, help="Refuse to run unless PyTorch is a ROCm build"
    )
    sub.add_argument(
        "--require-single-gpu",
        action="store_true",
        default=None,
        help="Refuse to run unless exactly one GPU is visible",
    )

    # Cached heads
    sub = command("cache-pooled", add_model_arguments, DATA, UPSTREAM, FIRST_TASKS, NUCLEOTIDE_LIMIT)
    sub.add_argument("--output", type=Path, required=True, help="The cache file (<model>.h5)")
    sub.add_argument("--batch-size", type=int, default=32, help="Most sequences per batch (default: %(default)s)")
    sub.add_argument(
        "--max-batch-tokens", type=int, default=16384, help="Token budget per batch (default: %(default)s)"
    )
    sub.add_argument(
        "--pilot-steps", type=int, default=100, help="Steps of the MLP timing pilot (default: %(default)s)"
    )
    sub = command("cache-tokens", add_model_arguments, DATA, TASK, NUCLEOTIDE_LIMIT)
    sub.add_argument("--output", type=Path, required=True, help="The token cache file")
    sub.add_argument("--pooled-reference", type=Path, required=True, help="The model's pooled cache")
    sub = command("run-cached", DATA, UPSTREAM, TASK, SEED, HEAD)
    sub.add_argument("--cache", type=Path, required=True, help="Pooled cache, or a token cache for CNN and ResNet")
    sub.add_argument("--output-dir", type=Path, required=True, help="Folder for the unit's checkpoints and results")
    sub.add_argument("--model", required=True, help="The alias the cache was built with")
    sub.add_argument("--epochs", type=int, default=EPOCHS, help="Epoch limit; use another --output-dir for smoke runs")
    sub = command("run-cached-pool", CACHES, DATA, UPSTREAM, RUN, MODELS, FIRST_TASKS, PER_GPU, EPOCHS_LIMIT, SEED)
    sub.add_argument("--threads", type=int, default=1, help="CPU threads per unit (default: %(default)s)")
    sub = command("aggregate-cached", RUN, DATA, MODELS, FIRST_TASKS, SEED, HEAD)
    sub.add_argument("--epochs", type=int, default=EPOCHS, help="The epoch limit every unit must have used")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command][0](args) or 0
