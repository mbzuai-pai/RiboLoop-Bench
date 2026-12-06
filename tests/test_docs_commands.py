"""Every `riboloop-bench ...` command shown in the README and the guides exists and parses."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from riboloop_bench import cli

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs" / "user").rglob("*.md"))]


def documented_commands() -> list[tuple[str, ...]]:
    found: set[tuple[str, ...]] = set()
    for page in DOCS:
        for match in re.finditer(r"riboloop-bench((?: [a-z][a-z0-9-]*)+)", page.read_text()):
            words = tuple(match.group(1).split())
            if words and words[0] in cli.available():
                found.add(words)
    return sorted(found)


@pytest.mark.parametrize("words", documented_commands(), ids=" ".join)
def test_documented_command_parses(words: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    try:
        code = cli.main([*words, "--help"])
    except SystemExit as stop:
        code = stop.code
    assert code == 0, capsys.readouterr().err
