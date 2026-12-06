"""``riboloop-bench rnatype``: score one model, or audit the pinned RIBOSPAN-FM data, plan and run sharded units,
collect and aggregate them."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.models.cards import add_model_arguments
from riboloop_bench.rnatype.config import DEFAULT_PROTOCOL


def _print(document: object) -> None:
    print(json.dumps(document, indent=2, sort_keys=True))


def _local_rank(group_size: int) -> int:
    """This process's GPU slot in a packed group: ``SLURM_LOCALID``, else ``LOCAL_RANK``, else 0."""
    rank = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", "0")))
    if not 0 <= rank < group_size:
        raise SystemExit(f"invalid local rank {rank} for group size {group_size}")
    return rank


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riboloop-bench rnatype", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser(
        "evaluate", help="Metrics and paper table of one carded model, in one process (no suite or manifest)"
    )
    add_model_arguments(evaluate)
    evaluate.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Writes rna_type/<alias>/metrics.*, rna_type/paper_table.* and rna_type/rfam_mapping.csv",
    )
    evaluate.add_argument(
        "--max-batch-tokens", type=int, default=16384, help="Encoded positions per batch (default: 16384)"
    )
    audit = commands.add_parser("audit", help="Audit record of the checkout's commit and the released tables")
    audit.add_argument("--output", type=Path, help="Also write the audit record to this JSON file")
    audit.add_argument(
        "--include-rfam-in-submodule", action="store_true", help="Also audit the Rfam object inside the checkout"
    )
    fetch = commands.add_parser("fetch-rfam", help="Download and verify the Rfam annotations (needs internet)")
    fetch.add_argument("--rfam-annotations", type=Path, required=True, help="Where to write the annotations")
    fetch.add_argument("--verify", action="store_true", help="Only verify an existing file")
    fetch.add_argument("--dry-run", action="store_true", help="Check the download URL without downloading")
    plan = commands.add_parser("manifest", help="Unit manifest and resource plan of a suite (+ long-context pairs)")
    plan.add_argument("--output", type=Path, required=True, help="Unit manifest (JSONL)")
    plan.add_argument("--resource-plan", type=Path, required=True, help="Resource plan (JSON)")
    plan.add_argument(
        "--pair-manifest",
        type=Path,
        help="Long-context pairs to write, in or below the manifest's directory (default: <profile>-pairs.jsonl)",
    )
    check = commands.add_parser("check-runtime", help="Runtime record: each protocol model encodes one short sequence")
    check.add_argument("--models", nargs="+", help="Protocol aliases (default: all)")
    check.add_argument(
        "--sequence-length", dest="length", type=int, default=12, help="Test sequence length (default: 12)"
    )
    run = commands.add_parser("run", help="Shard and state of one manifest unit, on one GPU (else the CPU)")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--index", type=int, help="Manifest unit index")
    which.add_argument(
        "--group-index",
        type=int,
        help="Resource-plan group: run unit group * the suite's group_size + rank (SLURM_LOCALID, else LOCAL_RANK)",
    )
    collect = commands.add_parser("collect", help="Gather units run in separate Run directories into one run directory")
    collect.add_argument(
        "--run-table", type=Path, required=True, help="TSV: unit_index, unit_id, run_id, run_dir (each unit's own Run)"
    )
    aggregate = commands.add_parser("aggregate", help="Merge complete shards, score, and write the paper tables")
    for command in (evaluate, aggregate):
        command.add_argument("--rfam-annotations", type=Path, required=True, help="Verified file from fetch-rfam")
    for command in (evaluate, audit, fetch, check):
        command.add_argument(
            "--protocol",
            type=Path,
            default=DEFAULT_PROTOCOL,
            help="Protocol file (default: configs/rnatype/protocol.yaml)",
        )
    for command in (plan, run, aggregate):
        command.add_argument("--suite", type=Path, required=True, help="Suite file (see configs/rnatype/suites/)")
    for command in (run, collect, aggregate):
        command.add_argument(
            "--manifest", type=Path, required=True, help="Unit manifest (JSONL) from the manifest command"
        )
        command.add_argument("--run-dir", type=Path, required=True, help="Campaign directory that holds the units")
    for command in (run, aggregate):
        command.add_argument("--pair-manifest", type=Path, help="Long-context pairs (default: the manifest's)")
    for command in (evaluate, audit, plan, run, aggregate):
        command.add_argument(
            "--upstream",
            type=Path,
            help="Pinned RIBOSPAN-FM checkout (default: vendor/RIBOSPAN-FM; RIBOLOOP_BENCH_VENDOR moves vendor/)",
        )
    for command in (evaluate, run):
        command.add_argument("--device", help="Device (default: the first visible accelerator, else the CPU)")
    for command in (check, run):
        command.add_argument(
            "--require-rocm",
            action="store_true",
            help="Refuse to run unless PyTorch is a ROCm build and exactly one GPU is visible",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from riboloop_bench.rnatype.config import load_protocol, load_suite
    from riboloop_bench.rnatype.manifest import load_manifest, pair_manifest_of

    if args.command == "evaluate":
        from riboloop_bench.models.cards import card_from_args
        from riboloop_bench.rnatype.rna_type import evaluate_card

        document = evaluate_card(
            load_protocol(args.protocol, upstream=args.upstream),
            card_from_args(args),
            rfam_annotations=args.rfam_annotations,
            output_dir=args.output_dir,
            model_path=args.model_path,
            device=args.device,
            max_batch_tokens=args.max_batch_tokens,
        )
        metrics = document["metrics"]
        _print(
            {space: {"accuracy": value["accuracy"], "purity": value["purity_mean"]} for space, value in metrics.items()}
        )
        return 0
    if args.command == "audit":
        from riboloop_bench.common.io import write_json_atomic
        from riboloop_bench.rnatype.provenance import audit_upstream

        protocol = load_protocol(args.protocol, upstream=args.upstream)
        result = audit_upstream(protocol, include_rfam=args.include_rfam_in_submodule)
        _print(result.to_dict())
        if args.output is not None:
            write_json_atomic(args.output, result.to_dict())
        return 0 if result.ok else 1
    if args.command == "fetch-rfam":
        from riboloop_bench.common.download import materialize_file, verify_file

        identity = load_protocol(args.protocol).data["rfam_annotations"]
        if args.verify:
            verify_file(args.rfam_annotations, identity)
            path = args.rfam_annotations.resolve()
        else:
            path = materialize_file(identity, args.rfam_annotations, dry_run=args.dry_run)
        state = "planned" if args.dry_run and not args.verify else "verified"
        _print({"state": state, "bytes": identity.bytes, "sha256": identity.sha256, "destination_name": path.name})
    elif args.command == "manifest":
        from riboloop_bench.rnatype.manifest import build_manifest

        suite = load_suite(args.suite, upstream=args.upstream)
        _print(build_manifest(suite, args.output, args.resource_plan, pair_output=args.pair_manifest))
    elif args.command == "check-runtime":
        from riboloop_bench.rnatype.worker import check_runtime

        protocol = load_protocol(args.protocol)
        _print(check_runtime(protocol, args.models, require_rocm=args.require_rocm, sequence_length=args.length))
    elif args.command == "run":
        from riboloop_bench.rnatype.worker import run_unit

        suite = load_suite(args.suite, upstream=args.upstream)
        units = load_manifest(args.manifest)
        group = args.group_index
        index = args.index if group is None else group * suite.group_size + _local_rank(suite.group_size)
        if not 0 <= index < len(units):
            raise SystemExit(f"unit index out of range: {index}")
        unit = units[index]
        pair_manifest = args.pair_manifest or pair_manifest_of(args.manifest, [unit])
        _print(
            run_unit(
                suite,
                unit,
                output_root=args.run_dir,
                pair_manifest=pair_manifest,
                require_rocm=args.require_rocm,
                device=args.device,
            )
        )
    elif args.command == "collect":
        from riboloop_bench.rnatype.collection import collect_runs, load_run_table

        _print(collect_runs(load_manifest(args.manifest), load_run_table(args.run_table), args.run_dir))
    else:
        from riboloop_bench.rnatype.aggregate import aggregate

        units = load_manifest(args.manifest)
        _print(
            aggregate(
                load_suite(args.suite, upstream=args.upstream),
                units,
                output_root=args.run_dir,
                rfam_annotations=args.rfam_annotations,
                pair_manifest=args.pair_manifest or pair_manifest_of(args.manifest, units),
            )
        )
    return 0
