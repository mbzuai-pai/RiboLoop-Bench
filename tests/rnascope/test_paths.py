from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.common.paths import repository_root
from riboloop_bench.rnascope import paths
from riboloop_bench.rnascope.upstream.registry import RNAScopeRegistry


def test_upstream_defaults_to_git_ignored_vendor_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.UPSTREAM_ENV, raising=False)
    assert paths.upstream_root() == repository_root() / "vendor" / "rnascope-upstream"
    assert paths.snapshot_manifest() == repository_root() / "configs" / "rnascope" / "RNASCOPE_SNAPSHOT.json"


def test_environment_override_redirects_the_upstream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fetched = tmp_path / "fetched"
    monkeypatch.setenv(paths.UPSTREAM_ENV, str(fetched))
    assert paths.upstream_root() == fetched


def test_spec_paths_resolve_into_the_upstream_or_the_repository(tmp_path: Path) -> None:
    upstream = tmp_path / "fetched"
    assert paths.resolve_spec_path("vendor/rnascope-upstream/configs/task.yaml", upstream) == (
        upstream / "configs" / "task.yaml"
    )
    assert paths.resolve_spec_path("configs/rnascope/data/rnascope-official.yaml", upstream) == (
        repository_root() / "configs/rnascope/data/rnascope-official.yaml"
    )


def test_missing_upstream_fails_with_fetch_instructions(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="fetch_upstream.py"):
        paths.require_upstream(tmp_path)
    with pytest.raises(FileNotFoundError, match="fetch_upstream.py"):
        RNAScopeRegistry(tmp_path).tasks()


def test_registry_reads_snapshot_id_from_committed_record(tmp_path: Path) -> None:
    record = tmp_path / "record.json"
    record.write_text('{"snapshot_id": "sha256:example"}')
    assert RNAScopeRegistry(tmp_path, record).snapshot_id() == "sha256:example"
    committed = RNAScopeRegistry(tmp_path).snapshot_id()
    assert committed.startswith("sha256:")
    assert RNAScopeRegistry(tmp_path).snapshot_manifest == repository_root() / paths.SNAPSHOT_MANIFEST
