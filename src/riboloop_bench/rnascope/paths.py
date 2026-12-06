"""Repository-relative locations of the fetched RNA-Scope source and its snapshot record.

The RNA-Scope source is not redistributed with this repository. ``scripts/rnascope/fetch_upstream.py``
builds a checksum-verified copy in the git-ignored ``vendor/rnascope-upstream/`` directory, or in the
directory named by ``RIBOLOOP_RNASCOPE_UPSTREAM``. RunSpecs keep the logical, repository-relative path
(``vendor/rnascope-upstream/...``) so manifests stay portable; :func:`resolve_spec_path` maps it to the
fetched source at run time.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from riboloop_bench.common.paths import repository_root

UPSTREAM_ENV = "RIBOLOOP_RNASCOPE_UPSTREAM"
"""Environment variable that overrides the fetched RNA-Scope source directory."""

UPSTREAM_DIR = "vendor/rnascope-upstream"
"""Default, git-ignored location of the fetched source, relative to the repository root."""

SNAPSHOT_MANIFEST = "configs/rnascope/RNASCOPE_SNAPSHOT.json"
"""Committed per-file checksum record of the corrected source snapshot."""

OFFICIAL_DATA = "configs/rnascope/data/rnascope-official.yaml"
"""Committed size and checksums of the official dataset archive and its extraction."""


def upstream_root() -> Path:
    """Return the fetched RNA-Scope source directory.

    Returns:
        ``$RIBOLOOP_RNASCOPE_UPSTREAM`` when set, else ``vendor/rnascope-upstream`` in this repository.
    """
    override = os.environ.get(UPSTREAM_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return repository_root() / UPSTREAM_DIR


def snapshot_manifest() -> Path:
    """Return the committed snapshot checksum record."""
    return repository_root() / SNAPSHOT_MANIFEST


def resolve_spec_path(relative: str, upstream: Path) -> Path:
    """Resolve a repository-relative RunSpec path.

    Args:
        relative: Portable path such as ``vendor/rnascope-upstream/configs/<task>.yaml``.
        upstream: The fetched RNA-Scope source.

    Returns:
        The physical path: paths below :data:`UPSTREAM_DIR` point into ``upstream``, others into this repository.
    """
    try:
        inside = PurePosixPath(relative).relative_to(UPSTREAM_DIR)
    except ValueError:
        return repository_root() / relative
    return upstream.joinpath(*inside.parts)


def require_upstream(root: Path) -> Path:
    """Fail with an actionable message when the RNA-Scope source has not been fetched."""
    if not (root / "train.py").is_file():
        raise FileNotFoundError(
            f"RNA-Scope source not found at {root}. Run `python scripts/rnascope/fetch_upstream.py --archive "
            f"<RNAscope.zip>` or set {UPSTREAM_ENV} to a verified extraction."
        )
    return root
