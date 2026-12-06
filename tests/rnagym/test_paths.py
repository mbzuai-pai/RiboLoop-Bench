"""Locating the repository root and the pinned vendor checkouts."""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.common.paths import VENDOR_ENV, repository_root, resolve_checkout, vendor_root


def test_repository_root_holds_the_benchmark_configs() -> None:
    """The inferred root is the checkout that ships ``configs/rnagym``."""
    assert (repository_root() / "configs" / "rnagym" / "protocol.yaml").is_file()


def test_vendor_root_defaults_to_the_repository_vendor_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the override the submodules are expected under ``<root>/vendor``."""
    monkeypatch.delenv(VENDOR_ENV, raising=False)
    assert vendor_root() == repository_root() / "vendor"
    assert resolve_checkout("vendor/RNAGym") == repository_root() / "vendor" / "RNAGym"


def test_vendor_override_relocates_vendor_paths_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The override moves ``vendor/*`` checkouts and leaves other repository paths alone."""
    monkeypatch.setenv(VENDOR_ENV, str(tmp_path))
    assert vendor_root() == tmp_path
    assert resolve_checkout("vendor/RNAGym") == tmp_path / "RNAGym"
    assert resolve_checkout("third_party/RNAGym") == repository_root() / "third_party" / "RNAGym"


def test_vendored_model_source_follows_the_vendor_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The RIBOSPAN-FM model sources are located under the overridden vendor root."""
    from riboloop_bench.models.vendored import DEFAULT_MODEL_SRC, MODEL_SRC_ENV, model_source_root

    monkeypatch.delenv(MODEL_SRC_ENV, raising=False)
    monkeypatch.setenv(VENDOR_ENV, str(tmp_path))
    (tmp_path / DEFAULT_MODEL_SRC).mkdir(parents=True)
    assert model_source_root() == tmp_path / DEFAULT_MODEL_SRC
