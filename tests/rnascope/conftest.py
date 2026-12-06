"""Shared fixtures for the RNA-Scope tests."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from riboloop_bench.rnascope.paths import UPSTREAM_ENV, upstream_root

ARCHIVE_ENV = "RIBOLOOP_RNASCOPE_ARCHIVE"


@pytest.fixture
def rnascope_upstream() -> Path:
    """Fetched RNA-Scope source; skip when `scripts/rnascope/fetch_upstream.py` has not been run."""
    root = upstream_root()
    if not (root / "train.py").is_file():
        pytest.skip("RNA-Scope source not fetched; run scripts/rnascope/fetch_upstream.py")
    return root


@pytest.fixture
def rnascope_archive() -> Path:
    """Official RNA-Scope source archive named by RIBOLOOP_RNASCOPE_ARCHIVE; skip when unavailable."""
    value = os.environ.get(ARCHIVE_ENV, "").strip()
    if not value or not Path(value).is_file():
        pytest.skip(f"set {ARCHIVE_ENV} to the official RNAscope.zip to run archive reproduction tests")
    return Path(value)


@dataclass(frozen=True)
class FakeRNAScope:
    """A two-task stand-in for the fetched source, its data view and a dataset manifest."""

    upstream: Path
    data: Path
    dataset_manifest: Path


def _write_fake_upstream(root: Path) -> None:
    """Two task configs, their train.py wrappers and trainer modules: enough for the registry."""
    (root / "configs").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "train.py").write_text(
        '@hydra.main(config_name="structure_second_structure")\ndef ss(cfg):\n    training_ss(cfg)\n'
        '@hydra.main(config_name="function_demo")\ndef fd(cfg):\n    training_demo(cfg)\n'
    )
    (root / "scripts" / "__init__.py").write_text(
        "from .structure_ss import training_ss\nfrom .function_demo import training_demo\n"
    )
    (root / "scripts" / "structure_ss.py").write_text("load(split='train')\nload(split='intra-family-test')\n")
    (root / "scripts" / "function_demo.py").write_text("load(split='train', species_name='human')\n")
    for name, path in (
        ("structure_second_structure", "dataset/ss/data.json"),
        ("function_demo", "dataset/demo/a.json"),
    ):
        (root / "configs" / f"{name}.yaml").write_text(
            f"seed: 42\ntask:\n  data_path: {path}\n  num_labels: 3\n"
            "  module_type: MLP # Choose between ['MLP', 'CNN', 'ResNet']\n"
        )


@pytest.fixture
def fake_rnascope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeRNAScope:
    """Enough source and data for the registry and the manifest, without the RNA-Scope release."""
    upstream = tmp_path / "upstream"
    _write_fake_upstream(upstream)
    monkeypatch.setenv(UPSTREAM_ENV, str(upstream))
    data = tmp_path / "data"
    (data / "ss").mkdir(parents=True)
    (data / "ss" / "data.json").write_text("[]")
    (data / "demo").mkdir()
    (data / "demo" / "a.json").write_text(json.dumps([{"category": 0}, {"category": 4}]))
    (data / "demo" / "b.json").write_text(json.dumps([{"category": 1}]))
    dataset_manifest = tmp_path / "dataset_manifest.json"
    dataset_manifest.write_text(json.dumps({"dataset_checksum": "sha256:abc", "upstream_snapshot": "x"}))
    return FakeRNAScope(upstream, data, dataset_manifest)
