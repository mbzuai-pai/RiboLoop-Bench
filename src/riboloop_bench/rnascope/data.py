"""Validate official RNA-Scope data and create a checksum-pinned symlink view."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, cast

from riboloop_bench.common.config import load_yaml
from riboloop_bench.common.io import write_json_atomic
from riboloop_bench.common.provenance import fingerprint, sha256_file


def relative_data_path(value: str) -> str:
    """A task config's ``data_path`` relative to the data view (its ``data/`` or ``dataset/`` prefix removed)."""
    parts = list(PurePosixPath(value).parts)
    if parts and parts[0] in {"data", "dataset", "datasets"}:
        parts.pop(0)
    if not parts or ".." in parts:
        raise ValueError(f"Unsafe RNA-Scope data path: {value}")
    return PurePosixPath(*parts).as_posix()


def required_paths(upstream_root: Path) -> list[str]:
    required: set[str] = set()
    for config_path in sorted((upstream_root / "configs").glob("*.yaml")):
        task = load_yaml(config_path).get("task", {})
        if not isinstance(task, dict):
            continue
        required.update(relative_data_path(str(value)) for key, value in task.items() if key.startswith("data_path"))
    return sorted(required)


def _select_data_root(source: Path, required: list[str]) -> Path:
    candidates = [source, source / "datasets", source / "dataset", source / "data"]
    candidates.extend(path for path in source.iterdir() if path.is_dir())
    scored = [
        (sum((candidate / relative).exists() for relative in required), candidate)
        for candidate in candidates
        if candidate.is_dir()
    ]
    if not scored:
        raise FileNotFoundError(f"No extracted RNA-Scope data directory found below {source}")
    score, selected = max(scored, key=lambda item: item[0])
    if score != len(required):
        missing = [relative for relative in required if not (selected / relative).exists()]
        raise FileNotFoundError(
            "Official RNA-Scope data is incomplete; missing configured files: " + ", ".join(missing)
        )
    return selected


def _runtime_exclusion(root: Path, path: Path) -> dict[str, str] | None:
    """Identify files that are runtime coordination state rather than dataset bytes."""
    relative = path.relative_to(root)
    if path.name == "lock.mdb" and any(part.endswith(".lmdb") for part in relative.parts[:-1]):
        return {
            "path": relative.as_posix(),
            "reason": "mutable_lmdb_lock",
        }
    return None


def _inventory(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    files: list[dict[str, Any]] = []
    excluded_runtime_files: list[dict[str, str]] = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        exclusion = _runtime_exclusion(root, path)
        if exclusion is not None:
            excluded_runtime_files.append(exclusion)
            continue
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return files, excluded_runtime_files


def _dataset_checksum(files: list[dict[str, Any]]) -> str:
    return "sha256:" + fingerprint(files)


def prepare_data_view(
    *,
    source: Path,
    view: Path,
    manifest_path: Path,
    upstream_root: Path,
    upstream_snapshot: str,
) -> dict[str, Any]:
    """Validate data bytes and create symlinks without changing any dataset file."""
    source = source.resolve()
    required = required_paths(upstream_root)
    data_root = _select_data_root(source, required)
    view.mkdir(parents=True, exist_ok=True)
    for child in sorted(data_root.iterdir()):
        destination = view / child.name
        if destination.is_symlink():
            if destination.resolve() != child.resolve():
                raise RuntimeError(f"Refusing to replace a different data symlink: {destination}")
            continue
        if destination.exists():
            raise RuntimeError(f"Refusing to replace an existing data-view path: {destination}")
        destination.symlink_to(child.resolve(), target_is_directory=child.is_dir())

    missing_from_view = [relative for relative in required if not (view / relative).exists()]
    if missing_from_view:
        raise RuntimeError("Prepared data view is incomplete: " + ", ".join(missing_from_view))

    files, excluded_runtime_files = _inventory(data_root)
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "upstream_snapshot": upstream_snapshot,
        "dataset_checksum": _dataset_checksum(files),
        "file_count": len(files),
        "total_bytes": sum(int(item["size"]) for item in files),
        "required_paths": required,
        "excluded_runtime_files": excluded_runtime_files,
        "files": files,
    }
    write_json_atomic(manifest_path, payload)
    return payload


def verify_data_view(*, view: Path, manifest_path: Path, upstream_snapshot: str | None = None) -> dict[str, Any]:
    manifest = cast(dict[str, Any], json.loads(manifest_path.read_text()))
    if upstream_snapshot is not None and manifest.get("upstream_snapshot") != upstream_snapshot:
        raise RuntimeError("RNA-Scope data manifest references a different upstream snapshot")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError(f"Invalid data manifest: {manifest_path}")
    observed: list[dict[str, Any]] = []
    failures: list[str] = []
    for entry in files:
        relative = str(entry["path"])
        path = view / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
            continue
        digest = sha256_file(path)
        if digest != entry["sha256"] or path.stat().st_size != int(entry["size"]):
            failures.append(f"checksum mismatch: {relative}")
        observed.append({"path": relative, "size": path.stat().st_size, "sha256": digest})
    if failures:
        raise RuntimeError("RNA-Scope data verification failed:\n" + "\n".join(failures))
    checksum = _dataset_checksum(observed)
    if checksum != manifest.get("dataset_checksum"):
        raise RuntimeError("RNA-Scope aggregate dataset checksum mismatch")
    return manifest


def verify_expected_metadata(*, payload: dict[str, Any], metadata_path: Path, archive: Path | None = None) -> None:
    """Match a prepared view and optional source archive to canonical public checksums."""
    expected = load_yaml(metadata_path)
    if not isinstance(expected.get("extracted"), dict):
        raise ValueError(f"Invalid expected data metadata: {metadata_path}")
    extracted = expected["extracted"]
    for key in ("file_count", "total_bytes", "dataset_checksum"):
        if payload.get(key) != extracted.get(key):
            raise RuntimeError(
                f"RNA-Scope official data metadata mismatch for {key}: "
                f"observed={payload.get(key)!r}, expected={extracted.get(key)!r}"
            )
    if archive is None:
        return
    archive_metadata = expected.get("archive")
    if not isinstance(archive_metadata, dict):
        raise ValueError(f"Expected archive metadata is missing: {metadata_path}")
    if archive.stat().st_size != int(archive_metadata["size"]):
        raise RuntimeError("RNA-Scope official archive size mismatch")
    if sha256_file(archive) != str(archive_metadata["sha256"]):
        raise RuntimeError("RNA-Scope official archive checksum mismatch")
