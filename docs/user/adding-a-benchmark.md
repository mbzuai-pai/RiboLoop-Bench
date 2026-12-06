# Adding a benchmark

A benchmark is one package under `src/riboloop_bench/`, one line in the command-line dispatcher, a guide and
tests. Models come from the shared model layer, so a new benchmark works for every carded model from the start.

## Layout

```text
src/riboloop_bench/<name>/
  __init__.py      one-line docstring: what the benchmark measures
  cli.py           main(argv): argparse subcommands; heavy imports inside each command
  data.py          building or verifying the inputs (if any)
  <task>.py        embedding extraction or scoring, through riboloop_bench.models
  metrics.py       pure functions from predictions to scores (unit-tested without a GPU)
configs/<name>/    protocols, suites, released splits (optional)
tests/<name>/      CPU tests; mark GPU tests with @pytest.mark.gpu
docs/user/benchmarks/<name>.md
```

Then add one line to `BENCHMARKS` in `src/riboloop_bench/cli.py`, the guide to `docs/mkdocs.yml`,
`docs/user/index.md` and the benchmark list in `README.md`, and the test folder to `BENCHMARKS` in the `Makefile`. If
the benchmark needs packages the others do not, add an extra in `pyproject.toml` (and its name in `all`), then run
`make lock`.

PhyloBench is the reference: `phylobench/cli.py` parses the commands, `phylobench/pipeline.py` runs them,
`phylobench/embed.py` extracts embeddings and `phylobench/metrics.py` scores them.

## The command line

Commands are exactly two levels, `riboloop-bench <name> <verb-noun>` in kebab-case (`rfam-extract`, not
`rfam extract`), and each help string says in a few words what the command produces. A command that does one of
these jobs has this name: `check-runtime` loads each model and runs one tiny input (a preflight), `prepare` builds or
checks the data view, and `aggregate` writes the final tables from finished units.

An option that means one of these things has this name:

| Meaning | Option |
|---|---|
| one input file or config | `--input` / `--config` (options, not positional arguments) |
| one output file | `--output` |
| a directory this command writes | `--output-dir` |
| a run or campaign directory several commands share (one writes it, the next reads it) | `--run-dir` |
| prepared benchmark data | `--data-dir` |
| model names: card aliases, or entries of the benchmark's own registry; never paths | `--model` (one) / `--models` |
| weights for the chosen card | `--model-path` (from `add_model_arguments`) |
| raw checkpoint path of a model that has no card | `--checkpoint` |
| an upstream or vendor checkout | `--upstream` |
| refuse to run without a GPU | `--require-gpu` |
| refuse to run unless exactly one GPU is visible | `--require-single-gpu` |
| refuse to run unless PyTorch is a ROCm build | `--require-rocm` |
| override a card's context length | `--nucleotide-limit` |
| RiboLoop loop count | `--k` |
| token budget per batch | `--max-batch-tokens` |
| compute precision / load dtype | `--precision` (`bfloat16`, `float32`) / `--dtype` |
| embedding width | `--hidden-size` |
| CPU threads | `--threads` |
| one unit of a manifest / one worker group | `--index` / `--group-index` |
| check existing files only, change nothing | `--verify` |

Output locations (`--output`, `--output-dir`, `--run-dir`) have no default relative to the current directory: make them
required. Every option has a short help string that starts with a capital letter and says what the option is. Keep a
more specific name when it is clearer (`--assays-dir`, `--cache-dir`), and do not add aliases.

```python
"""``riboloop-bench <name>``: one sentence on what the commands do."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.models.cards import add_model_arguments, card_from_args


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="riboloop-bench <name>", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Frozen embeddings of every input (needs a GPU)")
    add_model_arguments(extract)  # --model, --model-path, --models-file, --k
    evaluate = commands.add_parser("evaluate", help="Scores from the embeddings")
    evaluate.add_argument("--output-dir", type=Path, required=True, help="Directory for the score tables")
    for command in (extract, evaluate):
        command.add_argument("--data-dir", type=Path, required=True, help="Prepared benchmark data")
        command.add_argument("--run-dir", type=Path, required=True, help="Embeddings: extract writes, evaluate reads")
    args = parser.parse_args(argv)
    if args.command == "extract":
        from riboloop_bench.models import load_model, nucleotide_states  # imports torch

        adapter = load_model(card_from_args(args), path=args.model_path)
        ...
```

`riboloop-bench <name> <command> --help` then works, and only `<name>` is imported when it runs.

## Models

Never load a checkpoint directly. `load_model(card)` returns a frozen adapter for any carded model, and
`nucleotide_states(adapter, sequences)` returns one `[length, hidden]` float32 tensor per RNA; pool, cache or
probe those. For a model operating point other than the card's (a longer context, another loop count), override it
with `dataclasses.replace(card, nucleotide_limit=..., inference_k=...)`, or, in a registry file, with an entry
`{card: <alias>, nucleotide_limit: ...}` resolved by `riboloop_bench.models.card_for`. See [Models](models.md).

## Shared helpers

`riboloop_bench.common` holds what every benchmark needs and nothing model-specific:

| Module | Use it for |
|---|---|
| `common.io` | atomic JSON, text, CSV and JSONL writes |
| `common.provenance` | file checksums, canonical-JSON fingerprints of configs, Git commits, audits of a pinned checkout |
| `common.download` | checking a file against its recorded size and SHA-256, and downloading it atomically |
| `common.config` | loading YAML and validating fields (`ConfigError`) |
| `common.sharding` | balanced contiguous shards of a work list, and `slug` for the model or task part of a unit ID |
| `common.paths` | the repository root and the vendored checkouts |

## Checks

`make lint typecheck test` must pass; the CLI test in `tests/test_cli.py` checks that
`riboloop-bench <name> --help` works for every registered benchmark.
