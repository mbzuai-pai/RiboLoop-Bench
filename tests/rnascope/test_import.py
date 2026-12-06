"""Smoke tests for RNA-Scope package import wiring."""

from __future__ import annotations

import pytest


@pytest.mark.smoke
def test_package_import() -> None:
    import riboloop_bench.rnascope

    assert riboloop_bench.rnascope.__version__ == "0.1.0"
