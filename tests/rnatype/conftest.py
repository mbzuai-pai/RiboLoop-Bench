"""Shared pytest fixtures for the rnatype benchmark tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.rnatype.config import load_protocol


@pytest.fixture
def repo_root() -> Path:
    """Return the code repository root."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture
def ribospan_root() -> Path:
    """Return the pinned RIBOSPAN-FM checkout (honours ``RIBOLOOP_BENCH_VENDOR``)."""
    return load_protocol().checkout
