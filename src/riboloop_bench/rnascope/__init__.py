"""Frozen-model evaluation under the official RNA-Scope supervised downstream protocol.

Commands: ``riboloop-bench rnascope`` (:mod:`riboloop_bench.rnascope.cli`). The RNA-Scope source itself is
fetched and patched outside the package by ``scripts/rnascope/fetch_upstream.py``; see
``docs/user/benchmarks/rnascope.md``.
"""

from __future__ import annotations

from riboloop_bench import __version__

__all__ = ["__version__"]
