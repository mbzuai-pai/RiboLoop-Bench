"""The single command-line entry point dispatches to each benchmark's own parser."""

from __future__ import annotations

import re

import pytest

from riboloop_bench import cli


def test_lists_the_benchmarks_present_on_this_branch(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    listed = capsys.readouterr().out
    assert "models" in listed and "phylobench" in listed
    assert set(cli.available()) <= set(cli.BENCHMARKS)


def test_unknown_benchmark_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["no-such-benchmark"]) == 2
    assert "unknown benchmark" in capsys.readouterr().err


@pytest.mark.parametrize("benchmark", sorted(cli.available()))
def test_every_benchmark_prints_its_commands(benchmark: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main([benchmark, "--help"])
    assert stop.value.code == 0
    assert f"riboloop-bench {benchmark}" in capsys.readouterr().out


LISTED = {
    "rnascope": [
        "audit",
        "prepare",
        "check-runtime",
        "cache-pooled",
        "cache-tokens",
        "run-cached",
        "run-cached-pool",
        "aggregate-cached",
    ],
    "folding": ["fetch", "extract", "verify", "unit", "campaign", "summarize"],
    "analysis": ["folding-table", "check-folding-embeddings", "verify-folding"],
    "phylobench": ["build-vertmito", "date-clock", "quartets", "extract", "evaluate", "clock", "export"],
}
"""What ``--help`` lists: the commands of the public guides."""


@pytest.mark.parametrize("benchmark", sorted(LISTED))
def test_help_lists_exactly_the_public_commands(benchmark: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main([benchmark, "--help"])
    text = capsys.readouterr().out
    assert f"riboloop-bench {benchmark} [-h] <command> ..." in text
    listing = text.split("<command>\n", 1)[1].split("\noptions:", 1)[0]
    assert re.findall(r"^ {4}([a-z][a-z0-9-]*)", listing, re.MULTILINE) == LISTED[benchmark]
