"""Immutable input files: verify one against its recorded identity, or download one atomically and verify it."""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

from riboloop_bench.common.config import FileIdentity
from riboloop_bench.common.io import write_atomic
from riboloop_bench.common.provenance import CHUNK_SIZE, is_git_lfs_pointer, sha256_file


def verify_file(path: str | Path, identity: FileIdentity) -> None:
    """Require exact size and checksum for an immutable object."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    if is_git_lfs_pointer(file_path):
        raise ValueError(f"{file_path} is a Git LFS pointer, not the required object")
    if file_path.stat().st_size != identity.bytes:
        raise ValueError(f"size mismatch for {file_path}: {file_path.stat().st_size} != {identity.bytes}")
    digest = sha256_file(file_path)
    if digest != identity.sha256:
        raise ValueError(f"SHA-256 mismatch for {file_path}: {digest} != {identity.sha256}")


def materialize_file(identity: FileIdentity, destination: str | Path, *, dry_run: bool = False) -> Path:
    """Download one immutable object atomically and verify it; an already verified file is kept.

    A file that fails verification (an interrupted or corrupted download) is downloaded again, and the
    destination is replaced only by a verified copy. Run it on a machine with internet access; formal
    workers call :func:`verify_file` only and never access the network.
    """
    target = Path(destination).expanduser().resolve()
    if target.is_file():
        try:
            verify_file(target, identity)
            return target
        except ValueError:
            pass
    url = identity.download_url
    if not url:
        raise ValueError("no download URL is registered")
    if dry_run:
        return target

    def download(temporary: Path) -> None:
        request = urllib.request.Request(url, headers={"User-Agent": "riboloop-bench"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, CHUNK_SIZE)
            output.flush()
            os.fsync(output.fileno())
        verify_file(temporary, identity)

    return write_atomic(target, download)
