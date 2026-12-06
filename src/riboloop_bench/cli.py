"""``riboloop-bench <benchmark> <command> [options]``: one entry point for every benchmark.

Each benchmark package has a ``cli.py`` whose ``main(argv)`` parses ``<command> [options]`` with argparse
subcommands and imports anything heavy inside the command, so CPU-only commands never load a GPU stack.
Adding a benchmark means adding one line to :data:`BENCHMARKS`.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Sequence

BENCHMARKS = {
    "models": ("riboloop_bench.models.cli", "List model cards; check that a model loads"),
    "rnagym": ("riboloop_bench.rnagym.cli", "Zero-shot variant-effect prediction (RNAGym)"),
    "rnatype": ("riboloop_bench.rnatype.cli", "RNA-type identity of pooled embeddings; long context"),
    "rnascope": ("riboloop_bench.rnascope.cli", "Function and interaction tasks, heads on frozen states"),
    "folding": ("riboloop_bench.folding.cli", "Secondary structure from frozen states (RNA-LLM Folding)"),
    "splits": ("riboloop_bench.folding.stacked_splits.cli", "Stacked 2D splits of the Folding data"),
    "phylobench": ("riboloop_bench.phylobench.cli", "Phylogenetic signal in embeddings of orthologous RNAs"),
    "binding": ("riboloop_bench.binding.cli", "RNA-ligand binding-site dataset and splits"),
    "analysis": ("riboloop_bench.analysis.cli", "Result tables and independent checks"),
}
"""Benchmark name to (its ``cli`` module, one-line help)."""


def available() -> dict[str, tuple[str, str]]:
    """The benchmarks whose package is installed."""
    return {
        name: (module, text)
        for name, (module, text) in BENCHMARKS.items()
        if importlib.util.find_spec(module.rpartition(".")[0]) is not None and importlib.util.find_spec(module)
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    benchmarks = available()
    if not args or args[0] in ("-h", "--help"):
        width = max(map(len, benchmarks))
        rows = [f"  {name:<{width}}  {text}" for name, (_, text) in benchmarks.items()]
        print("usage: riboloop-bench <benchmark> <command> [options]\n\nbenchmarks:\n" + "\n".join(rows))
        return 0
    if args[0] not in benchmarks:
        print(f"unknown benchmark {args[0]!r}; choose from: {', '.join(benchmarks)}", file=sys.stderr)
        return 2
    module = importlib.import_module(benchmarks[args[0]][0])
    return int(module.main(args[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
