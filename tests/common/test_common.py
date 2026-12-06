"""Shared helpers: atomic writes, fingerprints, verified downloads, checkout audits, config checks, sharding."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from riboloop_bench.common.config import ConfigError, FileIdentity, load_yaml, require_positive_int
from riboloop_bench.common.download import materialize_file, verify_file
from riboloop_bench.common.io import read_jsonl, write_csv, write_json_atomic, write_jsonl
from riboloop_bench.common.provenance import audit_checkout, fingerprint, sha256_file
from riboloop_bench.common.sharding import shard_bounds


def test_json_writes_are_atomic_and_canonical(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "state.json"
    write_json_atomic(target, {"state": "running", "a": 1})
    write_json_atomic(target, {"state": "complete"})
    assert target.read_text() == json.dumps({"state": "complete"}, indent=2, sort_keys=True) + "\n"
    assert list(target.parent.iterdir()) == [target], "no temporary file may survive"


def test_csv_and_jsonl_round_trip(tmp_path: Path) -> None:
    write_csv(tmp_path / "t.csv", [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}])
    assert (tmp_path / "t.csv").read_text().splitlines() == ["x,y", "1,a", "2,b"]
    rows = [{"b": 2, "a": 1}, {"c": [1, 2]}]
    write_jsonl(tmp_path / "t.jsonl", rows)
    assert read_jsonl(tmp_path / "t.jsonl") == rows


def test_fingerprint_ignores_key_order(tmp_path: Path) -> None:
    assert fingerprint({"a": 1, "b": [1, 2]}) == fingerprint({"b": [1, 2], "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})
    (tmp_path / "f").write_bytes(b"abc")
    assert sha256_file(tmp_path / "f") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_config_checks(tmp_path: Path) -> None:
    (tmp_path / "ok.yaml").write_text("a: 1\n")
    (tmp_path / "bad.yaml").write_text("- 1\n")
    assert load_yaml(tmp_path / "ok.yaml") == {"a": 1}
    with pytest.raises(ConfigError):
        load_yaml(tmp_path / "bad.yaml")
    with pytest.raises(ConfigError):
        require_positive_int(True, "flag")


def test_shard_bounds_partition_exactly() -> None:
    """Shards cover the range once, with the remainder on the earliest shards."""
    bounds = [shard_bounds(70, 6, index) for index in range(6)]
    assert (bounds[0].start, bounds[-1].stop) == (0, 70)
    for previous, following in zip(bounds[:-1], bounds[1:], strict=True):
        assert previous.stop == following.start
    assert [bound.size for bound in bounds] == [12, 12, 12, 12, 11, 11]


def test_shard_bounds_reject_invalid_requests() -> None:
    with pytest.raises(ConfigError):
        shard_bounds(10, 11, 0)
    with pytest.raises(ConfigError):
        shard_bounds(10, 3, 3)


def test_atomic_writes_get_normal_permissions(tmp_path: Path) -> None:
    import os
    import stat

    write_json_atomic(tmp_path / "a.json", {"x": 1})
    mask = os.umask(0)
    os.umask(mask)
    assert stat.S_IMODE((tmp_path / "a.json").stat().st_mode) == 0o666 & ~mask


def test_materialize_replaces_a_bad_copy_and_verify_rejects_lfs_pointers(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    source.write_bytes(b"released object")
    identity = FileIdentity("x.zip", source.stat().st_size, sha256_file(source), download_url=source.as_uri())
    target = tmp_path / "out" / "x.zip"
    target.parent.mkdir()
    target.write_bytes(b"released")  # an interrupted download
    assert materialize_file(identity, target).read_bytes() == b"released object"
    target.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
    with pytest.raises(ValueError, match="Git LFS pointer"):
        verify_file(target, identity)


def test_checkout_audit_keeps_both_saved_records(tmp_path: Path) -> None:
    (tmp_path / "table.tsv").write_bytes(b"released table")
    (tmp_path / "pointer.gz").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], check=True
    )
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    table = FileIdentity("table.tsv", 14, sha256_file(tmp_path / "table.tsv"))
    identities = {
        "table": table,
        "pointer": FileIdentity("pointer.gz", 9000, "a" * 64),
        "missing": FileIdentity("missing.tsv", 7, "b" * 64),
    }
    expected = [
        {"name": n, "relative_path": i.relative_path, "expected_bytes": i.bytes, "expected_sha256": i.sha256}
        for n, i in identities.items()
    ]
    pointer_sha = sha256_file(tmp_path / "pointer.gz")

    gym = audit_checkout(tmp_path, head.strip(), identities)  # RNAGym's record
    assert gym.ok is False and gym.commit_ok is True
    assert gym.to_dict()["files"] == [
        expected[0] | {"actual_bytes": 14, "actual_sha256": table.sha256, "present": True, "ok": True},
        expected[1] | {"actual_bytes": 56, "actual_sha256": pointer_sha, "present": True, "ok": False},
        expected[2] | {"actual_bytes": None, "actual_sha256": None, "present": False, "ok": False},
    ]
    rnatype = audit_checkout(tmp_path, "0" * 40, identities, lfs_record=True)  # RNA-Type's record
    assert set(rnatype.to_dict()) == {"expected_commit", "actual_commit", "commit_ok", "files", "ok"}
    assert rnatype.to_dict()["files"] == [
        expected[0] | {"actual_bytes": 14, "actual_sha256": table.sha256, "lfs_pointer": False, "ok": True},
        expected[1] | {"actual_bytes": 56, "actual_sha256": pointer_sha, "lfs_pointer": True, "ok": False},
        expected[2] | {"actual_bytes": -1, "actual_sha256": "", "lfs_pointer": False, "ok": False},
    ]
