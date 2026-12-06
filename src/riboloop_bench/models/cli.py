"""``riboloop-bench models``: list the model cards; check that a model loads and embeds."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.models.cards import add_model_arguments, card_from_args, load_cards


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="riboloop-bench models", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="One row per card: alias, family, source, context, alphabet, K")
    listing.add_argument("--models-file", type=Path, help="Card file (default: configs/models.yaml)")
    check = commands.add_parser("check", help="Load one model and embed a probe RNA (needs its weights)")
    add_model_arguments(check)
    check.add_argument("--device", help="Torch device (default: the first GPU, else the CPU)")
    args = parser.parse_args(argv)
    if args.command == "list":
        header = ("alias", "family", "source", "context", "alphabet", "K")
        rows = [header] + [
            (c.alias, c.family, c.source, str(c.nucleotide_limit), c.alphabet, str(c.inference_k or ""))
            for c in load_cards(args.models_file).values()
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
        for row in rows:
            print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())
        return
    from riboloop_bench.models import load_model, nucleotide_states

    card = card_from_args(args)
    adapter = load_model(card, path=args.model_path, device=args.device)
    try:
        states = nucleotide_states(adapter, ["GGAUCCGAAAGGAUCC", "ACGUN"])
        print(f"{card.alias}: family {card.family}, nucleotide states {[tuple(s.shape) for s in states]}")
    finally:
        adapter.close()
