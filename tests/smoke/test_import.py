"""Smoke tests for package import wiring."""

from __future__ import annotations


def test_package_import() -> None:
    import riboloop_bench

    assert riboloop_bench.__version__ == "0.1.0"
