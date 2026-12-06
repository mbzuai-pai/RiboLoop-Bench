"""Immutable upstream and file provenance."""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.common.provenance import is_git_lfs_pointer
from riboloop_bench.rnatype.config import load_protocol
from riboloop_bench.rnatype.provenance import audit_upstream


def test_lfs_pointer_detection(tmp_path: Path) -> None:
    regular = tmp_path / "regular.txt"
    regular.write_text("abc", encoding="utf-8")
    assert not is_git_lfs_pointer(regular)
    pointer = tmp_path / "object.gz"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:8bfd203c8fc773f0d0c5f41c6ce7568d6df468574818278a6ad535fd870a0a7e\n"
        "size 442628509\n",
        encoding="utf-8",
    )
    assert is_git_lfs_pointer(pointer)


@pytest.mark.upstream
def test_pinned_upstream_commit_and_released_tsvs() -> None:
    result = audit_upstream(load_protocol())
    assert result.ok
    assert result.actual_commit == "898821f6594e7385d5064a676233ac8a0e1b9edf"
