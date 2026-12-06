"""Worker-level contracts that do not need weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from riboloop_bench.common.config import ConfigError
from riboloop_bench.rnagym.config import load_suite
from riboloop_bench.rnagym.manifest import generate_units
from riboloop_bench.rnagym.worker import load_batch_overrides, verify_unit


def test_batch_overrides_read_a_sweep_report(tmp_path: Path) -> None:
    """A tuning report is consumed directly, without a transcription step."""
    report = {
        "window_lengths": {"short": 70, "median": 195, "long": 5592},
        "models": {
            "RNA-FM": {"recommendation": {"batch_size": 128, "variants_per_second": 900.0}},
            "RIBOSPAN-1K-15": {"recommendation": {"batch_size": 32}},
            "Broken": {"loaded": False, "error_type": "AdapterError"},
        },
    }
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert load_batch_overrides(path) == {"RNA-FM": 128, "RIBOSPAN-1K-15": 32}


def test_batch_overrides_read_a_bare_mapping(tmp_path: Path) -> None:
    """A hand-written alias-to-size mapping also works."""
    path = tmp_path / "bare.json"
    path.write_text(json.dumps({"RNA-FM": 64}), encoding="utf-8")
    assert load_batch_overrides(path) == {"RNA-FM": 64}
    assert load_batch_overrides(None) == {}


def test_verify_unit_rejects_a_changed_registry(configs: Path) -> None:
    """A unit generated under a different registry cannot be executed."""
    suite = load_suite(configs / "suites" / "smoke.yaml")
    unit = generate_units(suite)[0]
    stale = type(unit)(**{**unit.to_dict(), "models_sha256": "0" * 64})
    with pytest.raises(ConfigError, match="model registry changed"):
        verify_unit(suite, stale)


def test_verify_unit_accepts_a_matching_unit(configs: Path) -> None:
    """A freshly generated unit passes its own verification."""
    suite = load_suite(configs / "suites" / "full.yaml")
    for unit in generate_units(suite):
        spec = verify_unit(suite, unit)
        assert spec.alias == unit.model_alias
