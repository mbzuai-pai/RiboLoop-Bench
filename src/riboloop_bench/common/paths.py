"""Locate the repository root and the pinned vendor checkouts.

The RNAGym benchmark (``vendor/RNAGym``) and the RIBOSPAN-FM model sources
(``vendor/RIBOSPAN-FM``) are Git submodules at the repository root. By default they are
found relative to this source tree, which is correct for an editable install or a direct
``PYTHONPATH=src`` run. ``RIBOLOOP_BENCH_VENDOR`` overrides the vendor directory, which is
what a non-editable install or a relocated checkout needs.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

VENDOR_ENV = "RIBOLOOP_BENCH_VENDOR"
"""Environment variable naming the directory that holds ``RNAGym/`` and ``RIBOSPAN-FM/``."""

VENDOR_DIRNAME = "vendor"


def repository_root() -> Path:
    """Return the repository root inferred from this file's location (``src/riboloop_bench/common``)."""
    return Path(__file__).resolve().parents[3]


def vendor_root() -> Path:
    """Return the vendor directory, honouring :data:`VENDOR_ENV` when it is set."""
    override = os.environ.get(VENDOR_ENV)
    if override:
        return Path(override).expanduser()
    return repository_root() / VENDOR_DIRNAME


def resolve_checkout(submodule_path: str) -> Path:
    """Resolve a protocol's ``submodule_path`` (for example ``vendor/RNAGym``) to a directory.

    A path under ``vendor/`` resolves against :func:`vendor_root` (so :data:`VENDOR_ENV` applies), any other path
    against :func:`repository_root`. Commands that take ``--upstream`` use that directory instead.
    """
    parts = PurePosixPath(submodule_path).parts
    if parts and parts[0] == VENDOR_DIRNAME:
        return vendor_root().joinpath(*parts[1:])
    return repository_root() / submodule_path
