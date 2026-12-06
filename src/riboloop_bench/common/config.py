"""Loading and validating YAML configs: one error type, the field checks every protocol uses, and the portable-config
audit and file identities of the locked protocols."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or violates its protocol."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """A YAML file whose top level is a mapping."""
    location = Path(path)
    with location.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must contain a top-level mapping")
    return value


def require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{field} must be a mapping")
    return cast(Mapping[str, Any], value)


def require_sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ConfigError(f"{field} must be a list")
    return cast(Sequence[Any], value)


def require_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{field} must be a positive integer")
    return int(value)


def require_hex(value: Any, field: str, length: int) -> str:
    text = str(value)
    if len(text) != length or any(character not in "0123456789abcdef" for character in text):
        raise ConfigError(f"{field} must be {length} lowercase hexadecimal characters")
    return text


PRIVATE_KEYS = frozenset(
    {
        "account",
        "credential",
        "credentials",
        "host",
        "hostname",
        "job_id",
        "node",
        "nodes",
        "partition",
        "port",
        "proxy",
        "qos",
        "scheduler",
        "ssh",
        "token",
        "user",
        "username",
    }
)
"""Scheduler, host and credential fields, which a portable config must not contain."""


def audit_portable(value: Any, *, references: frozenset[str] = frozenset(), trail: tuple[str, ...] = ()) -> None:
    """Reject private runtime identity in a portable document: any :data:`PRIVATE_KEYS` field or absolute path.

    Absolute paths are allowed only under ``references``, the keys that point at another config file.
    """
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).lower() in PRIVATE_KEYS:
                raise ConfigError(f"portable config contains private runtime field: {'.'.join((*trail, str(key)))}")
            audit_portable(child, references=references, trail=(*trail, str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            audit_portable(child, references=references, trail=(*trail, str(index)))
    elif isinstance(value, str) and value.startswith("/") and len(value.split("/")) > 3:
        referenced = bool(trail) and trail[-1] in references
        if not referenced:
            raise ConfigError(f"portable config contains an absolute runtime path at {'.'.join(trail) or '<root>'}")


@dataclass(frozen=True)
class FileIdentity:
    """One immutable input file: its location, size and SHA-256, and optionally its row count and source URL."""

    relative_path: str
    bytes: int
    sha256: str
    rows: int | None = None
    download_url: str | None = None


def file_identity(value: Any, field: str) -> FileIdentity:
    """A ``{relative_path, bytes, sha256, rows?, download_url?}`` entry."""
    item = require_mapping(value, field)
    if not item.get("relative_path"):
        raise ConfigError(f"{field}.relative_path is required")
    rows = item.get("rows")
    return FileIdentity(
        relative_path=str(item["relative_path"]),
        bytes=require_positive_int(item.get("bytes"), f"{field}.bytes"),
        sha256=require_hex(item.get("sha256"), f"{field}.sha256", 64),
        rows=None if rows is None else require_positive_int(rows, f"{field}.rows"),
        download_url=str(item["download_url"]) if item.get("download_url") else None,
    )
