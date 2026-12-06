from __future__ import annotations

import json
from pathlib import Path

import pytest

from riboloop_bench.rnascope.data import prepare_data_view, verify_data_view, verify_expected_metadata


def test_prepare_data_builds_symlink_view_and_checksum(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    configs = upstream / "configs"
    configs.mkdir(parents=True)
    (configs / "task.yaml").write_text(
        """
seed: 42
task:
  data_path: dataset/example/data.json
"""
    )
    source = tmp_path / "download" / "datasets" / "example"
    source.mkdir(parents=True)
    (source / "data.json").write_text(json.dumps([{"split": "train", "sequence": "ACGU"}]))
    view = tmp_path / "view"
    manifest = tmp_path / "dataset_manifest.json"
    payload = prepare_data_view(
        source=tmp_path / "download",
        view=view,
        manifest_path=manifest,
        upstream_root=upstream,
        upstream_snapshot="sha256:upstream",
    )
    assert (view / "example").is_symlink()
    assert payload["file_count"] == 1
    assert payload["dataset_checksum"].startswith("sha256:")
    assert (
        verify_data_view(
            view=view,
            manifest_path=manifest,
            upstream_snapshot="sha256:upstream",
        )["dataset_checksum"]
        == payload["dataset_checksum"]
    )


def test_prepare_data_accepts_configured_lmdb_directory(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    configs = upstream / "configs"
    configs.mkdir(parents=True)
    (configs / "task.yaml").write_text(
        """
seed: 42
task:
  data_path: dataset/contact/example.lmdb
"""
    )
    source = tmp_path / "download" / "contact" / "example.lmdb"
    source.mkdir(parents=True)
    (source / "data.mdb").write_bytes(b"official-lmdb-bytes")
    view = tmp_path / "view"
    manifest = tmp_path / "dataset_manifest.json"

    payload = prepare_data_view(
        source=tmp_path / "download",
        view=view,
        manifest_path=manifest,
        upstream_root=upstream,
        upstream_snapshot="sha256:upstream",
    )

    assert (view / "contact" / "example.lmdb").is_dir()
    assert payload["files"] == [
        {
            "path": "contact/example.lmdb/data.mdb",
            "size": 19,
            "sha256": "1457238595c99c42e1c0327938608db06e70ba487c2f9ec4c2da223e377ede9f",
        }
    ]


def test_prepare_data_excludes_mutable_lmdb_lock_from_checksum(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    configs = upstream / "configs"
    configs.mkdir(parents=True)
    (configs / "task.yaml").write_text(
        """
seed: 42
task:
  data_path: dataset/contact/example.lmdb
"""
    )
    source = tmp_path / "download" / "contact" / "example.lmdb"
    source.mkdir(parents=True)
    (source / "data.mdb").write_bytes(b"official-lmdb-bytes")
    lock = source / "lock.mdb"
    lock.write_bytes(b"runtime-lock-state-v1")
    view = tmp_path / "view"
    manifest = tmp_path / "dataset_manifest.json"

    payload = prepare_data_view(
        source=tmp_path / "download",
        view=view,
        manifest_path=manifest,
        upstream_root=upstream,
        upstream_snapshot="sha256:upstream",
    )

    assert [entry["path"] for entry in payload["files"]] == ["contact/example.lmdb/data.mdb"]
    assert payload["excluded_runtime_files"] == [
        {
            "path": "contact/example.lmdb/lock.mdb",
            "reason": "mutable_lmdb_lock",
        }
    ]
    lock.write_bytes(b"runtime-lock-state-v2")
    verified = verify_data_view(
        view=view,
        manifest_path=manifest,
        upstream_snapshot="sha256:upstream",
    )
    assert verified["dataset_checksum"] == payload["dataset_checksum"]


def test_expected_metadata_rejects_different_dataset_checksum(tmp_path: Path) -> None:
    metadata = tmp_path / "expected.yaml"
    metadata.write_text(
        """
extracted:
  file_count: 1
  total_bytes: 19
  dataset_checksum: sha256:expected
"""
    )
    with pytest.raises(RuntimeError, match="dataset_checksum"):
        verify_expected_metadata(
            payload={"file_count": 1, "total_bytes": 19, "dataset_checksum": "sha256:different"},
            metadata_path=metadata,
        )
