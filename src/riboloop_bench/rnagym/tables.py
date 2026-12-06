"""Export leaderboard tables as CSV, JSON, and Markdown.

A cell is a number only when it rests on a completed measurement. Anything else is written
as the placeholder symbol rather than as a zero, a blank, or an imputed value, so a
partially covered campaign cannot read as a complete one.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riboloop_bench.common.io import write_json_atomic
from riboloop_bench.rnagym.metrics import METRICS, RNA_TYPES, aggregate_by_depth, aggregate_by_rna_type

PLACEHOLDER = "⏳"
"""Written where a required cell is not evidence-ready."""

DECIMALS = 3


def _format(value: Any) -> str:
    if value is None:
        return PLACEHOLDER
    try:
        number = float(value)
    except (TypeError, ValueError):
        return PLACEHOLDER
    if np.isnan(number):
        return PLACEHOLDER
    return f"{number:.{DECIMALS}f}"


def _model_order(frame: pd.DataFrame, model_order: Sequence[str] | None) -> list[str]:
    present = list(dict.fromkeys(frame["Model"].tolist()))
    if not model_order:
        return present
    ordered = [model for model in model_order if model in present]
    return ordered + [model for model in present if model not in ordered]


def strip_score_suffix(column: str) -> str:
    """Return a display label for a score column name."""
    return column[: -len("_score")] if column.endswith("_score") else column


def rna_type_markdown(
    aggregate: pd.DataFrame,
    metric: str,
    *,
    rna_types: Sequence[str] = RNA_TYPES,
    model_order: Sequence[str] | None = None,
    highlight: Sequence[str] = (),
) -> str:
    """Render one metric's RNA-type table.

    Args:
        aggregate: Output of :func:`riboloop_bench.rnagym.metrics.aggregate_by_rna_type`.
        metric: One of :data:`riboloop_bench.rnagym.metrics.METRICS`.
        rna_types: Column order.
        model_order: Row order; unlisted models are appended in first-seen order.
        highlight: Models rendered in bold, conventionally the models under test.

    Returns:
        A GitHub-flavoured Markdown table with an ``All`` macro-average column.
    """
    header = f"| Model | {' | '.join(rna_types)} | All |"
    divider = "| --- |" + " --- |" * (len(rna_types) + 1)
    lines = [header, divider]
    highlighted = set(highlight)
    for model in _model_order(aggregate, model_order):
        row = aggregate[aggregate["Model"] == model].iloc[0]
        label = strip_score_suffix(str(model))
        display = f"**{label}**" if label in highlighted or model in highlighted else label
        cells = [_format(row.get(f"{metric}_{rna_type}_Mean")) for rna_type in rna_types]
        cells.append(_format(row.get(f"{metric}_All_Mean")))
        lines.append(f"| {display} | {' | '.join(cells)} |")
    return "\n".join(lines)


def depth_markdown(
    aggregate: pd.DataFrame,
    metric: str,
    *,
    model_order: Sequence[str] | None = None,
    highlight: Sequence[str] = (),
) -> str:
    """Render one metric's mutation-depth table."""
    depths = ("single", "multiple", "All")
    lines = [f"| Model | {' | '.join(depths)} |", "| --- |" + " --- |" * len(depths)]
    highlighted = set(highlight)
    for model in _model_order(aggregate, model_order):
        label = strip_score_suffix(str(model))
        display = f"**{label}**" if label in highlighted or model in highlighted else label
        cells: list[str] = []
        for depth in depths:
            match = aggregate[(aggregate["Model"] == model) & (aggregate["Depth"] == depth)]
            cells.append(_format(match.iloc[0][f"{metric}_Mean"]) if len(match) else PLACEHOLDER)
        lines.append(f"| {display} | {' | '.join(cells)} |")
    return "\n".join(lines)


def coverage_summary(assay_table: pd.DataFrame, *, expected_assays: int) -> dict[str, Any]:
    """Summarize how much of the matrix is evidence-ready.

    A cell counts as ready only when its Spearman value is finite, which is the same
    condition the tables use to decide between a number and a placeholder.
    """
    overall = assay_table[assay_table["Depth"] == "overall"]
    models = sorted(overall["Model"].unique().tolist())
    per_model: dict[str, dict[str, int]] = {}
    for model in models:
        rows = overall[overall["Model"] == model]
        ready = int(rows["Spearman"].notna().sum())
        per_model[strip_score_suffix(str(model))] = {
            "assays_ready": ready,
            "assays_expected": expected_assays,
            "variants": int(rows["variants"].sum()),
        }
    total_ready = sum(entry["assays_ready"] for entry in per_model.values())
    return {
        "models": len(models),
        "expected_cells": len(models) * expected_assays,
        "ready_cells": total_ready,
        "complete": total_ready == len(models) * expected_assays,
        "per_model": per_model,
    }


def write_tables(
    assay_table: pd.DataFrame,
    output_dir: str | Path,
    *,
    expected_assays: int,
    model_order: Sequence[str] | None = None,
    highlight: Sequence[str] = (),
    provenance: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write every leaderboard artifact for one campaign snapshot.

    Returns:
        A mapping of artifact name to written path.
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    by_type = aggregate_by_rna_type(assay_table)
    by_depth = aggregate_by_depth(assay_table)

    assay_path = target / "assay_level_results.csv"
    assay_table.to_csv(assay_path, index=False)
    written["assay_level"] = assay_path

    type_path = target / "results_by_rna_type.csv"
    by_type.to_csv(type_path, index=False)
    written["by_rna_type"] = type_path

    depth_path = target / "results_by_mutation_depth.csv"
    by_depth.to_csv(depth_path, index=False)
    written["by_depth"] = depth_path

    sections: list[str] = []
    for metric in METRICS:
        by_type_markdown = rna_type_markdown(by_type, metric, model_order=model_order, highlight=highlight)
        by_depth_markdown = depth_markdown(by_depth, metric, model_order=model_order, highlight=highlight)
        sections.append(f"### {metric} by RNA type\n\n{by_type_markdown}")
        sections.append(f"### {metric} by mutation depth\n\n{by_depth_markdown}")
    markdown_path = target / "leaderboard.md"
    markdown_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    written["markdown"] = markdown_path

    summary = {
        "coverage": coverage_summary(assay_table, expected_assays=expected_assays),
        "provenance": provenance or {},
    }
    written["summary"] = write_json_atomic(target / "summary.json", summary)
    return written
