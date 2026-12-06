"""Combining predictions and gating aggregation on complete evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riboloop_bench.rnagym.collection import CollectionError, combine_assay, load_unit_states, require_units_complete
from riboloop_bench.rnagym.config import load_suite
from riboloop_bench.rnagym.manifest import generate_units


def _ground_truth() -> pd.DataFrame:
    return pd.DataFrame({"mutant": ["A1G", "A2G", "A3G", "A4G"], "DMS_score": [0.1, 0.2, 0.3, 0.4]})


def test_inner_join_restricts_to_shared_variants() -> None:
    """Under the inner policy every model is compared on the same variants."""
    predictions = {
        "alpha_score": pd.DataFrame({"mutant": ["A1G", "A2G", "A3G"], "alpha_score": [1.0, 2.0, 3.0]}),
        "beta_score": pd.DataFrame({"mutant": ["A2G", "A3G", "A4G"], "beta_score": [1.0, 2.0, 3.0]}),
    }
    combined, record = combine_assay(_ground_truth(), predictions, join="inner")
    assert combined["mutant"].tolist() == ["A2G", "A3G"]
    assert record["retained_variants"] == 2
    assert record["ground_truth_variants"] == 4


def test_left_join_preserves_ground_truth_coverage() -> None:
    """Under the left policy each model keeps its own coverage."""
    predictions = {"alpha_score": pd.DataFrame({"mutant": ["A1G", "A3G"], "alpha_score": [1.0, 3.0]})}
    combined, record = combine_assay(_ground_truth(), predictions, join="left")
    assert len(combined) == 4
    assert record["retained_variants"] == 4
    assert int(combined["alpha_score"].isna().sum()) == 2


def test_combine_rejects_an_unknown_join_policy() -> None:
    """Only the two documented policies are accepted."""
    with pytest.raises(CollectionError, match="join policy"):
        combine_assay(_ground_truth(), {}, join="outer")


def test_combine_rejects_a_frame_without_its_score_column() -> None:
    """A prediction frame missing its column is an error, not a silent NaN column."""
    with pytest.raises(CollectionError, match="missing"):
        combine_assay(_ground_truth(), {"alpha_score": pd.DataFrame({"mutant": ["A1G"]})}, join="inner")


def test_duplicate_variants_are_collapsed_deterministically() -> None:
    """A duplicated mutant keeps its first occurrence on both sides."""
    truth = pd.DataFrame({"mutant": ["A1G", "A1G", "A2G"], "DMS_score": [0.1, 0.9, 0.2]})
    predictions = {"alpha_score": pd.DataFrame({"mutant": ["A1G", "A1G", "A2G"], "alpha_score": [1.0, 5.0, 2.0]})}
    combined, _ = combine_assay(truth, predictions, join="inner")
    assert combined["mutant"].tolist() == ["A1G", "A2G"]
    assert np.isclose(combined.iloc[0]["alpha_score"], 1.0)


def _write_state(root: Path, unit, state: str, **overrides) -> None:
    record = {**unit.to_dict(), "state": state, **overrides}
    path = root / "units" / unit.unit_id / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def test_aggregation_gate_requires_every_unit(configs: Path, tmp_path: Path) -> None:
    """A missing or unfinished unit blocks aggregation."""
    suite = load_suite(configs / "suites" / "smoke.yaml")
    units = generate_units(suite)

    with pytest.raises(CollectionError, match="no state file"):
        require_units_complete(units, tmp_path)

    for unit in units:
        _write_state(tmp_path, unit, "complete")
    _write_state(tmp_path, units[-1], "failed")
    with pytest.raises(CollectionError, match="not complete"):
        require_units_complete(units, tmp_path)

    for unit in units:
        _write_state(tmp_path, unit, "complete")
    assert len(require_units_complete(units, tmp_path)) == len(units)


def test_aggregation_gate_rejects_stale_fingerprints(configs: Path, tmp_path: Path) -> None:
    """A result produced under a different protocol cannot be aggregated."""
    suite = load_suite(configs / "suites" / "smoke.yaml")
    units = generate_units(suite)
    for unit in units:
        _write_state(tmp_path, unit, "complete")
    _write_state(tmp_path, units[0], "complete", protocol_sha256="0" * 64)
    with pytest.raises(CollectionError, match="protocol_sha256"):
        require_units_complete(units, tmp_path)


def test_unit_states_are_loadable(configs: Path, tmp_path: Path) -> None:
    """State records round-trip from disk."""
    units = generate_units(load_suite(configs / "suites" / "smoke.yaml"))
    for unit in units:
        _write_state(tmp_path, unit, "complete")
    states = load_unit_states(units, tmp_path)
    assert {state.unit_id for state in states} == {unit.unit_id for unit in units}
    assert all(state.state == "complete" for state in states)


def test_partial_aggregation_sees_only_complete_units(configs: Path, tmp_path: Path) -> None:
    """A partial snapshot is built from finished units, not from any prediction file present."""
    from riboloop_bench.rnagym.collection import complete_unit_aliases

    suite = load_suite(configs / "suites" / "smoke.yaml")
    units = generate_units(suite)
    assert complete_unit_aliases(units, tmp_path) == set()

    _write_state(tmp_path, units[0], "complete")
    _write_state(tmp_path, units[1], "running")
    assert complete_unit_aliases(units, tmp_path) == {units[0].model_alias}


def test_partial_aggregation_ignores_a_stale_complete_unit(configs: Path, tmp_path: Path) -> None:
    """A unit completed under a different registry is not eligible for a partial snapshot."""
    from riboloop_bench.rnagym.collection import complete_unit_aliases

    suite = load_suite(configs / "suites" / "smoke.yaml")
    units = generate_units(suite)
    _write_state(tmp_path, units[0], "complete", models_sha256="0" * 64)
    assert complete_unit_aliases(units, tmp_path) == set()
