"""Fetch and locate the upstream RNA-LLM Folding checkout.

The upstream repository is never copied into this repository: ``riboloop-bench folding fetch``
clones it at :data:`UPSTREAM_COMMIT` into a git-ignored directory and applies ``patches/rna-llm-folding/``. Its
location is ``$RIBOLOOP_FOLDING_UPSTREAM`` when set, else ``vendor/rna-llm-folding`` at the repository root.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from riboloop_bench.common.paths import repository_root
from riboloop_bench.common.provenance import git_head

UPSTREAM_URL = "https://github.com/sinc-lab/rna-llm-folding.git"
UPSTREAM_COMMIT = "278f5e3a9fe2551fca8819e6eb78b2785144f689"
UPSTREAM_ENV = "RIBOLOOP_FOLDING_UPSTREAM"
#: Environment variable naming a clone URL or mirror instead of :data:`UPSTREAM_URL`.
UPSTREAM_URL_ENV = "RIBOLOOP_FOLDING_UPSTREAM_URL"

DEFAULT_UPSTREAM = repository_root() / "vendor" / "rna-llm-folding"
PATCH_DIR = repository_root() / "patches" / "rna-llm-folding"

# Files that must exist in a usable checkout.
_REQUIRED = ("src/train_model.py", "src/test_model.py", "data/ArchiveII.csv")


class UpstreamNotFoundError(FileNotFoundError):
    """Raised when the upstream checkout is missing or incomplete."""


class UpstreamError(RuntimeError):
    """Raised when the checkout is at another commit or its patches neither apply nor are applied."""


def upstream_root(path: str | os.PathLike[str] | None = None) -> Path:
    """Return the upstream checkout location without checking that it exists.

    Args:
        path: Explicit location. When ``None``, ``$RIBOLOOP_FOLDING_UPSTREAM`` is used if set,
            otherwise ``vendor/rna-llm-folding`` at the repository root.
    """
    return Path(path or os.environ.get(UPSTREAM_ENV) or DEFAULT_UPSTREAM).expanduser().resolve()


def require_upstream(path: str | os.PathLike[str] | None = None) -> Path:
    """Return the upstream checkout location, failing if it is not usable.

    Raises:
        UpstreamNotFoundError: If required upstream files are missing.
    """
    root = upstream_root(path)
    missing = [name for name in _REQUIRED if not (root / name).is_file()]
    if missing:
        raise UpstreamNotFoundError(
            f"RNA-LLM Folding upstream not found at {root} (missing: {', '.join(missing)}). "
            f"Run riboloop-bench folding fetch or set {UPSTREAM_ENV}."
        )
    return root


def embeddings_dir(path: str | os.PathLike[str] | None = None) -> Path:
    """Return ``data/embeddings`` inside the checkout, where upstream training reads HDF5 files.

    Upstream ``train_model.py`` and ``test_model.py`` open ``data/embeddings/<emb>.h5`` relative to
    their working directory, which our runners set to the upstream root.
    """
    return upstream_root(path) / "data" / "embeddings"


def _git(*args: str | Path, check: bool = False, quiet: bool = False) -> bool:
    """Run one git command; return whether it succeeded (``check`` raises instead, ``quiet`` hides its errors)."""
    stderr = subprocess.DEVNULL if quiet else None
    return subprocess.run(["git", *map(str, args)], stderr=stderr, check=check).returncode == 0


def fetch_upstream(
    path: str | os.PathLike[str] | None = None,
    *,
    verify: bool = False,
    url: str | None = None,
    commit: str = UPSTREAM_COMMIT,
    patch_dir: Path = PATCH_DIR,
) -> Path:
    """Clone the upstream (if missing), verify its commit and apply every patch that is not applied yet.

    Re-running is safe: the commit is re-verified and applied patches are skipped.

    Args:
        path: Destination; see :func:`upstream_root`.
        verify: Only verify; fail if the checkout is missing or a patch is not applied.
        url: Clone URL; default ``$RIBOLOOP_FOLDING_UPSTREAM_URL``, else :data:`UPSTREAM_URL`.
        commit: Commit the checkout must be at.
        patch_dir: Folder of ``*.patch`` files, applied in name order.

    Raises:
        UpstreamNotFoundError: If ``verify`` finds no checkout, or the destination is not a git checkout.
        UpstreamError: For another commit, no patches, or a patch that neither applies nor is applied.
        subprocess.CalledProcessError: If cloning or checking out fails.
    """
    destination = upstream_root(path)
    if not destination.exists():
        if verify:
            raise UpstreamNotFoundError(f"{destination} does not exist; run without --verify")
        source = url or os.environ.get(UPSTREAM_URL_ENV) or UPSTREAM_URL
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {source} into {destination}", flush=True)
        # A blobless clone only downloads the files of the checked-out commit.
        if not _git("clone", "--quiet", "--filter=blob:none", "--no-checkout", source, destination):
            shutil.rmtree(destination, ignore_errors=True)
            _git("clone", "--quiet", "--no-checkout", source, destination, check=True)
        _git("-C", destination, "-c", "advice.detachedHead=false", "checkout", "-q", "--detach", commit, check=True)
    elif not (destination / ".git").exists():
        raise UpstreamNotFoundError(f"{destination} exists but is not a git checkout; remove it or set {UPSTREAM_ENV}")

    head = git_head(destination)
    if head != commit:
        raise UpstreamError(f"{destination} is at {head}, expected {commit}")
    patches = sorted(patch_dir.glob("*.patch"))
    if not patches:
        raise UpstreamError(f"no patches found in {patch_dir}")
    for patch in patches:
        if _git("-C", destination, "apply", "--reverse", "--check", patch, quiet=True):
            print(f"already applied: {patch.name}")
        elif verify:
            raise UpstreamError(f"not applied: {patch.name}")
        elif _git("-C", destination, "apply", "--check", patch):
            _git("-C", destination, "apply", patch, check=True)
            print(f"applied: {patch.name}")
        else:
            raise UpstreamError(f"{patch.name} neither applies nor is already applied; the checkout has other changes")
    print(f"RNA-LLM Folding upstream ready at {destination} (commit {commit[:7]})")
    return destination
