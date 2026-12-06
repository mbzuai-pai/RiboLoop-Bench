"""``riboloop-bench analysis``: tables and independent checks built on benchmark outputs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riboloop-bench analysis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    table = commands.add_parser("folding-table", help="Cross-model RNA-LLM Folding table from folding summaries")
    table.add_argument(
        "--config", type=Path, required=True, help="YAML run list (see configs/analysis/folding_table.example.yaml)"
    )
    table.add_argument("--output-dir", type=Path, required=True, help="Folder for the JSON and Markdown tables")
    table.add_argument("--stem", default="folding_all_models", help="Output file stem (default: folding_all_models)")

    gate = commands.add_parser("check-folding-embeddings", help="Check the frozen HDF5 embeddings before the heads")
    verify = commands.add_parser("verify-folding", help="Re-score a finished RNA-LLM Folding run")
    for command, layout in ((gate, "embeddings/"), (verify, "outputs/, summary/")):
        command.add_argument("--data-dir", type=Path, required=True, help="Released Folding data (ArchiveII.csv, ...)")
        command.add_argument("--run-dir", type=Path, required=True, help=f"Run directory with {layout}")
    gate.add_argument("--model", required=True, help="Embedding name: files are <model>_<dataset>.h5")
    gate.add_argument("--hidden-size", type=int, default=1280, help="Embedding width (default: 1280)")
    verify.add_argument("--models", nargs="+", required=True, help="Embedding names")
    verify.add_argument("--hidden-size", type=int, help="Embedding width the heads read (linear_in)")
    verify.add_argument("--skip-embeddings", action="store_true", help="Do not reopen the frozen HDF5 embeddings")
    verify.add_argument("--rerun", action="store_true", help="Relaxed head checks, no test-log or embedding checks")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "folding-table":
        from riboloop_bench.analysis.folding_table import build, load_config, write_outputs

        rows, main_table, family_table = build(load_config(args.config))
        write_outputs(rows, main_table, family_table, args.output_dir, args.stem)
        print(main_table)
        print("ROWS", len(rows), "MAIN_VALUES", len(rows) * 5, "FAMILY_VALUES", len(rows) * 9)
    elif args.command in ("check-folding-embeddings", "verify-folding"):
        run_folding_check(parser, args)


def run_folding_check(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """The RNA-LLM Folding embedding gate and the verifier; every failed check raises ``VerificationError``."""
    from riboloop_bench.analysis import folding_verify as folding

    embeddings = args.run_dir / "embeddings"
    if args.command == "check-folding-embeddings":
        for line in folding.check_embeddings(args.data_dir, embeddings, args.model, args.hidden_size):
            print(line, flush=True)
    elif args.command == "verify-folding":
        gate = not (args.skip_embeddings or args.rerun)
        if gate and args.hidden_size is None:
            parser.error("--hidden-size is required for the embedding gate (or pass --skip-embeddings)")
        for model in args.models if gate else ():
            for line in folding.check_embeddings(args.data_dir, embeddings, model, args.hidden_size):
                print(line, flush=True)
        result = folding.verify_campaign(
            args.data_dir,
            args.run_dir,
            args.models,
            hidden_size=None if args.rerun else args.hidden_size,
            head_log_markers=("Random seed: 42",) if args.rerun else folding.DEFAULT_HEAD_LOG_MARKERS,
            test_log_markers=() if args.rerun else folding.DEFAULT_TEST_LOG_MARKERS,
        )
        if args.rerun:
            print(json.dumps({
                "decision": "PASS",
                "new_predictors": result.units,
                "new_predictions": result.predictions,
                "combined_main_rows": len(result.main_scores),
                "combined_family_rows": len(result.family_scores),
                "max_main_score_error": result.max_main_error,
                "max_family_score_error": result.max_family_error,
            }))  # fmt: skip
        else:
            print(
                f"FOLDING_VERIFY_PASS model={','.join(args.models)} embeddings={0 if args.skip_embeddings else 3} "
                f"predictors={result.units} predictions={result.predictions} main_rows={len(result.main_scores)} "
                f"family_rows={len(result.family_scores)} family_macro_median_F1={result.family_macro:.8f}",
                flush=True,
            )
