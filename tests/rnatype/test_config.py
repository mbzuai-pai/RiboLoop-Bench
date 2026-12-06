"""Portable protocol and suite validation, and the models the shipped protocol resolves to."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from riboloop_bench.common.config import ConfigError
from riboloop_bench.common.paths import VENDOR_ENV
from riboloop_bench.models.cards import MODELS_FILE_ENV
from riboloop_bench.rnatype.config import load_protocol, load_suite


def _protocol_with(repo_root: Path, tmp_path: Path, edit: Any) -> Path:
    document = yaml.safe_load((repo_root / "configs/rnatype/protocol.yaml").read_text())
    edit(document)
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_shipped_models_resolve_to_the_locked_snapshots() -> None:
    """Snapshot of the two locked entries before they named cards; outputs keep these names and settings."""
    resolved = [
        (m.alias, m.revision, m.path_env, m.hidden_size, m.k, m.encoded_token_limit, m.nucleotide_limit)
        for m in load_protocol().models
    ]
    assert resolved == [
        (
            "Riboloop-10M-Base",
            "34277cf309f7427a928a642f816e6e9367040cb6",
            "RIBOLOOP_10M_MODEL_PATH",
            640,
            12,
            1024,
            1022,
        ),
        (
            "Riboloop-100M-Base",
            "a7371b39f444dce996940801c5fc9c5b0658c8ce",
            "RIBOLOOP_100M_MODEL_PATH",
            2048,
            12,
            1024,
            1022,
        ),
    ]


def test_full_suite_locks_24_units(repo_root: Path) -> None:
    suite = load_suite(repo_root / "configs/rnatype/suites/full.yaml")
    assert (suite.expected_units, suite.expected_groups, suite.group_size) == (24, 3, 8)


def test_a_batch_budget_must_hold_one_full_length_sequence(repo_root: Path, tmp_path: Path) -> None:
    shutil.copy(repo_root / "configs/rnatype/protocol.yaml", tmp_path)
    document = yaml.safe_load((repo_root / "configs/rnatype/suites/full.yaml").read_text())
    document.update(protocol="protocol.yaml")
    document["rna_type"]["batch_token_budget"]["Riboloop-100M-Base"] = 1023
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"nucleotide_limit \+ 2 .*'Riboloop-100M-Base': 1024"):
        load_suite(suite)


def test_upstream_replaces_the_vendor_checkout(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--upstream`` names the checkout; without it ``RIBOLOOP_BENCH_VENDOR`` moves vendor/. Outputs stay the same."""
    shipped = load_protocol().fingerprint
    monkeypatch.setenv(VENDOR_ENV, str(tmp_path / "vendor"))
    assert load_protocol().checkout == tmp_path / "vendor/RIBOSPAN-FM"
    moved = load_suite(repo_root / "configs/rnatype/suites/full.yaml", upstream=tmp_path / "ribospan")
    assert moved.protocol.checkout == (tmp_path / "ribospan").resolve()
    assert moved.protocol.fingerprint == shipped


def test_model_entries_reject_unknown_keys(repo_root: Path, tmp_path: Path) -> None:
    def old_style(document: dict[str, Any]) -> None:
        document["models"][0]["k"] = 12

    def retired_encoder(document: dict[str, Any]) -> None:
        document["models"][0]["encoder"] = "riboloop"

    for edit in (old_style, retired_encoder):
        with pytest.raises(ConfigError, match="unknown keys"):
            load_protocol(_protocol_with(repo_root, tmp_path, edit))


def test_protocol_rejects_private_scheduler_fields(repo_root: Path, tmp_path: Path) -> None:
    def edit(document: dict[str, Any]) -> None:
        document["scheduler"] = {"qos": "example-qos"}

    with pytest.raises(ConfigError, match="private runtime field"):
        load_protocol(_protocol_with(repo_root, tmp_path, edit))


def test_fingerprint_covers_the_cards(repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Editing a card the protocol names changes the protocol fingerprint, so stale shards are refused."""
    shipped = load_protocol().fingerprint
    cards = yaml.safe_load((repo_root / "configs/models.yaml").read_text())
    next(card for card in cards["models"] if card["alias"] == "10M-Alpha")["revision"] = "20260101"
    edited = tmp_path / "models.yaml"
    edited.write_text(yaml.safe_dump(cards), encoding="utf-8")
    monkeypatch.setenv(MODELS_FILE_ENV, str(edited))
    assert load_protocol().fingerprint != shipped
