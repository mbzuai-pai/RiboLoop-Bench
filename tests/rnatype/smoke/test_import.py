"""Smoke tests for package import wiring."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.smoke


def test_package_import() -> None:
    import riboloop_bench.rnatype

    assert riboloop_bench.rnatype.__version__ == "0.1.0"
