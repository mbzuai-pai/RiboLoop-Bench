"""Atomic file writes: a reader never sees a half-written file, and a crash leaves the old file intact."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


def write_atomic(path: str | Path, write: Callable[[Path], object]) -> Path:
    """Call ``write(temporary)`` on a file beside ``path``, then rename it over ``path``."""
    location = Path(path)
    location.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{location.name}.", suffix=".tmp", dir=location.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        write(temporary)
        temporary.chmod(0o666 & ~_umask())  # mkstemp creates 0600; give the file normal permissions
        temporary.replace(location)
    finally:
        temporary.unlink(missing_ok=True)
    return location


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def write_text_atomic(path: str | Path, text: str) -> Path:
    return write_atomic(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def write_json_atomic(path: str | Path, payload: Mapping[str, Any] | Sequence[Any]) -> Path:
    """Indented, key-sorted JSON with a trailing newline."""
    return write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv(path: str | Path, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> Path:
    """Write dict rows as CSV (columns: ``fieldnames``, else the first row's keys), atomically."""
    rows = list(rows)
    columns = list(fieldnames or (rows[0].keys() if rows else []))

    def write(temporary: Path) -> None:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    return write_atomic(path, write)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    """One key-sorted JSON object per line."""
    return write_text_atomic(path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
