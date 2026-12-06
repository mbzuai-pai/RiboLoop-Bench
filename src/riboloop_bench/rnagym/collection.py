"""Gather per-model predictions into the combined per-assay tables the metrics consume.

The join policy is an explicit protocol choice, not an implementation detail:

``inner``
    Keep only variants every selected model scored. All models are then compared on an
    identical variant set, which is what the upstream merger does and what makes a
    cross-model ranking defensible.

``left``
    Keep every ground-truth variant and let each model's coverage stand on its own. This
    maximizes per-model coverage but means two models' numbers can rest on different
    variant sets.

Either way the retained row count is recorded per assay, so a coverage difference is
visible in the evidence rather than hidden inside an average.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from riboloop_bench.models.spec import ModelSpec
from riboloop_bench.rnagym.assays import (
    ASSAY_SCORE_COLUMN,
    MUTANT_COLUMN,
    AssayReference,
    assay_table_path,
    load_assay_table,
)
from riboloop_bench.rnagym.manifest import UnitSpec

JOIN_POLICIES = ("inner", "left")


class CollectionError(RuntimeError):
    """Raised when collected evidence is incomplete or inconsistent."""


@dataclass(frozen=True)
class UnitState:
    """The terminal state of one unit as recorded on disk."""

    unit_id: str
    state: str
    record: Mapping[str, Any]


def load_unit_states(units: Sequence[UnitSpec], run_dir: str | Path) -> list[UnitState]:
    """Load every unit's state record.

    Raises:
        CollectionError: When a state file is missing or unreadable.
    """
    root = Path(run_dir)
    states: list[UnitState] = []
    for unit in units:
        path = root / "units" / unit.unit_id / "state.json"
        if not path.is_file():
            raise CollectionError(f"{unit.unit_id}: no state file; the unit has not run")
        try:
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
        except json.JSONDecodeError as error:
            raise CollectionError(f"{unit.unit_id}: state file is not valid JSON") from error
        states.append(UnitState(unit_id=unit.unit_id, state=str(record.get("state", "unknown")), record=record))
    return states


def require_units_complete(units: Sequence[UnitSpec], run_dir: str | Path) -> list[UnitState]:
    """Gate aggregation on complete, fingerprint-matching unit states.

    Raises:
        CollectionError: When any unit is not complete or carries stale fingerprints.
    """
    states = load_unit_states(units, run_dir)
    by_id = {state.unit_id: state for state in states}
    incomplete = [state.unit_id for state in states if state.state != "complete"]
    if incomplete:
        raise CollectionError(f"{len(incomplete)} unit(s) are not complete: {incomplete[:10]}")
    for unit in units:
        record = by_id[unit.unit_id].record
        for field in ("suite_sha256", "protocol_sha256", "models_sha256", "upstream_commit"):
            if record.get(field) != getattr(unit, field):
                raise CollectionError(f"{unit.unit_id}: recorded {field} does not match the current manifest")
    return states


def complete_unit_aliases(units: Sequence[UnitSpec], run_dir: str | Path) -> set[str]:
    """Return the model aliases whose units reached a complete, fingerprint-matching state.

    A partial snapshot must be built from completed units, not from whatever prediction files
    happen to exist. Predictions are written per assay as a unit progresses, so their presence
    proves work started, not that a unit finished.
    """
    aliases: set[str] = set()
    by_id = {unit.unit_id: unit for unit in units}
    root = Path(run_dir)
    for unit_id, unit in by_id.items():
        path = root / "units" / unit_id / "state.json"
        if not path.is_file():
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
        except json.JSONDecodeError:
            continue
        if record.get("state") != "complete":
            continue
        fingerprints = ("suite_sha256", "protocol_sha256", "models_sha256")
        if any(record.get(field) != getattr(unit, field) for field in fingerprints):
            continue
        aliases.add(unit.model_alias)
    return aliases


def combine_assay(
    ground_truth: pd.DataFrame,
    predictions: Mapping[str, pd.DataFrame],
    *,
    join: str = "inner",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join one assay's ground truth with each model's score column.

    Args:
        ground_truth: Frame with ``mutant`` and ``DMS_score``.
        predictions: Model score column name to prediction frame.
        join: ``inner`` or ``left``.

    Returns:
        The combined frame and an accounting record.

    Raises:
        CollectionError: On an unknown join policy or a prediction frame missing its column.
    """
    if join not in JOIN_POLICIES:
        raise CollectionError(f"unknown join policy {join!r}; expected one of {list(JOIN_POLICIES)}")

    columns = [column for column in (MUTANT_COLUMN, ASSAY_SCORE_COLUMN) if column in ground_truth.columns]
    combined = ground_truth[columns].copy()
    combined = combined.drop_duplicates(subset=[MUTANT_COLUMN], keep="first")
    initial = len(combined)

    per_model: dict[str, int] = {}
    for score_column, frame in predictions.items():
        if score_column not in frame.columns:
            raise CollectionError(f"prediction frame is missing the '{score_column}' column")
        side = frame[[MUTANT_COLUMN, score_column]].dropna(subset=[MUTANT_COLUMN])
        side = side.drop_duplicates(subset=[MUTANT_COLUMN], keep="first")
        per_model[score_column] = int(side[score_column].notna().sum())
        combined = combined.merge(side, on=MUTANT_COLUMN, how=join)

    return combined, {
        "ground_truth_variants": initial,
        "retained_variants": len(combined),
        "join": join,
        "scored_per_model": per_model,
    }


def collect_combined(
    references: Sequence[AssayReference],
    models: Sequence[ModelSpec],
    *,
    assays_dir: str | Path,
    run_dir: str | Path,
    destination: str | Path,
    join: str = "inner",
) -> dict[str, Any]:
    """Build and write the combined per-assay tables for a set of models.

    An assay is written only when every selected model produced a prediction file for it,
    so a partially scored assay cannot silently enter an aggregate.
    """
    root = Path(run_dir)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    skipped: list[dict[str, Any]] = []
    accounting: dict[str, Any] = {}

    for reference in references:
        source = assay_table_path(assays_dir, reference.dms_id)
        if source is None:
            skipped.append({"dms_id": reference.dms_id, "reason": "missing_ground_truth"})
            continue

        predictions: dict[str, pd.DataFrame] = {}
        missing: list[str] = []
        for model in models:
            path = root / "predictions" / model.alias / f"{reference.dms_id}.csv"
            if not path.is_file():
                missing.append(model.alias)
                continue
            predictions[model.score_column] = pd.read_csv(path)
        if missing:
            skipped.append({"dms_id": reference.dms_id, "reason": "missing_predictions", "models": missing})
            continue

        combined, record = combine_assay(load_assay_table(source), predictions, join=join)
        combined.to_csv(target / f"{reference.dms_id}.csv", index=False)
        written.append(reference.dms_id)
        accounting[reference.dms_id] = record

    return {
        "assays_written": len(written),
        "assays_skipped": len(skipped),
        "join": join,
        "models": [model.alias for model in models],
        "skipped": skipped,
        "accounting": accounting,
    }


def load_combined(destination: str | Path, references: Sequence[AssayReference]) -> dict[str, pd.DataFrame]:
    """Load the combined tables that exist for the given references."""
    target = Path(destination)
    frames: dict[str, pd.DataFrame] = {}
    for reference in references:
        path = target / f"{reference.dms_id}.csv"
        if path.is_file():
            frames[reference.dms_id] = pd.read_csv(path)
    return frames
