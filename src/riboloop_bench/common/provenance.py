"""Checksums, canonical-JSON fingerprints, Git commits and audits of pinned checkouts for provenance records."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from riboloop_bench.common.config import FileIdentity

CHUNK_SIZE = 8 * 1024 * 1024


class ProvenanceError(RuntimeError):
    """Raised when required provenance cannot be established."""


def sha256_stream(handle: BinaryIO, chunk_size: int = CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    while chunk := handle.read(chunk_size):
        digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return sha256_stream(handle)


def fingerprint(document: Mapping[str, Any] | list[Any]) -> str:
    """SHA-256 of canonical JSON (sorted keys, no whitespace): equal documents, equal fingerprints."""
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_head(path: str | Path) -> str:
    """The resolved HEAD commit of a Git working tree."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, check=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ProvenanceError(f"cannot resolve the Git HEAD of {Path(path).name}") from error
    return completed.stdout.strip()


def is_git_lfs_pointer(path: str | Path) -> bool:
    """Return whether a file contains a Git LFS pointer rather than its object."""
    file_path = Path(path)
    if not file_path.is_file() or file_path.stat().st_size > 4096:
        return False
    return file_path.read_bytes()[:256].startswith(b"version https://git-lfs.github.com/spec/v1\n")


@dataclass(frozen=True)
class FileAudit:
    """One declared file of a checkout; ``actual_bytes`` and ``actual_sha256`` are ``None`` when it is absent."""

    name: str
    identity: FileIdentity
    actual_bytes: int | None
    actual_sha256: str | None
    lfs_pointer: bool

    @property
    def ok(self) -> bool:
        """True when the file is not a Git LFS pointer and both its size and digest match."""
        expected = (self.identity.bytes, self.identity.sha256)
        return not self.lfs_pointer and (self.actual_bytes, self.actual_sha256) == expected

    def to_dict(self, *, lfs_record: bool) -> dict[str, Any]:
        """The saved record. RNAGym's has ``present`` and nulls for an absent file; RNA-Type's (``lfs_record``) has
        ``lfs_pointer`` and ``-1`` and ``""``."""
        record: dict[str, Any] = {
            "name": self.name,
            "relative_path": self.identity.relative_path,
            "expected_bytes": self.identity.bytes,
            "actual_bytes": self.actual_bytes,
            "expected_sha256": self.identity.sha256,
            "actual_sha256": self.actual_sha256,
            "ok": self.ok,
        }
        if not lfs_record:
            return record | {"present": self.actual_bytes is not None}
        if self.actual_bytes is None:
            record |= {"actual_bytes": -1, "actual_sha256": ""}
        return record | {"lfs_pointer": self.lfs_pointer}


@dataclass(frozen=True)
class UpstreamAudit:
    """A pinned checkout: its commit against the locked one, and each declared file against its identity."""

    expected_commit: str
    actual_commit: str
    files: tuple[FileAudit, ...]
    lfs_record: bool = False

    @property
    def commit_ok(self) -> bool:
        return self.expected_commit == self.actual_commit

    @property
    def ok(self) -> bool:
        """True when the commit and every declared file verify."""
        return self.commit_ok and all(audit.ok for audit in self.files)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable, path-free record."""
        return {
            "expected_commit": self.expected_commit,
            "actual_commit": self.actual_commit,
            "commit_ok": self.commit_ok,
            "ok": self.ok,
            "files": [audit.to_dict(lfs_record=self.lfs_record) for audit in self.files],
        }


def audit_checkout(
    checkout: Path, commit: str, identities: Mapping[str, FileIdentity], *, lfs_record: bool = False
) -> UpstreamAudit:
    """Audit ``checkout`` against the locked ``commit`` and each named file identity, in the given order.

    ``lfs_record`` selects RNA-Type's saved file record (see :meth:`FileAudit.to_dict`).
    """

    def audit(name: str, identity: FileIdentity) -> FileAudit:
        path = checkout / identity.relative_path
        present = path.is_file()
        return FileAudit(
            name=name,
            identity=identity,
            actual_bytes=path.stat().st_size if present else None,
            actual_sha256=sha256_file(path) if present else None,
            lfs_pointer=is_git_lfs_pointer(path),
        )

    files = tuple(audit(name, identity) for name, identity in identities.items())
    return UpstreamAudit(expected_commit=commit, actual_commit=git_head(checkout), files=files, lfs_record=lfs_record)
