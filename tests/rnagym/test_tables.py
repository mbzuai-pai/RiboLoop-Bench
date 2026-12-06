"""Table export, placeholders, and coverage accounting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from riboloop_bench.rnagym.metrics import RNA_TYPES, aggregate_by_depth, aggregate_by_rna_type
from riboloop_bench.rnagym.tables import (
    PLACEHOLDER,
    coverage_summary,
    depth_markdown,
    rna_type_markdown,
    strip_score_suffix,
    write_tables,
)


def _table(with_gap: bool = False) -> pd.DataFrame:
    rows = []
    for rna_type in RNA_TYPES:
        for model in ("alpha_score", "beta_score"):
            for depth in ("overall", "single", "multiple"):
                value = np.nan if (with_gap and model == "beta_score" and rna_type == "tRNA") else 0.5
                rows.append(
                    {
                        "DMS_ID": f"{rna_type}_0",
                        "RNA_TYPE": rna_type,
                        "Model": model,
                        "Depth": depth,
                        "Spearman": value,
                        "AUC": value,
                        "MCC": value,
                        "variants": 0 if np.isnan(value) else 30,
                    }
                )
    return pd.DataFrame(rows)


def test_missing_cells_render_as_placeholders() -> None:
    """An unmeasured cell is a placeholder, never a zero."""
    markdown = rna_type_markdown(aggregate_by_rna_type(_table(with_gap=True)), "Spearman")
    assert PLACEHOLDER in markdown
    beta = [line for line in markdown.splitlines() if line.startswith("| beta")][0]
    assert beta.count(PLACEHOLDER) >= 2, "a missing type mean also voids the macro average"


def test_markdown_has_one_row_per_model_and_an_all_column() -> None:
    """The rendered table matches the RNA-type layout."""
    markdown = rna_type_markdown(aggregate_by_rna_type(_table()), "Spearman", highlight=["alpha"])
    lines = markdown.splitlines()
    assert lines[0].startswith("| Model |")
    assert lines[0].rstrip().endswith("All |")
    assert len(lines) == 2 + 2
    assert "**alpha**" in markdown, "models under test are emphasized"


def test_depth_markdown_lists_both_strata_and_their_mean() -> None:
    """The depth table carries single, multiple, and their average."""
    markdown = depth_markdown(aggregate_by_depth(_table()), "AUC")
    assert "single" in markdown and "multiple" in markdown and "All" in markdown


def test_strip_score_suffix() -> None:
    """A display label drops the score-column suffix."""
    assert strip_score_suffix("Riboloop-100M-Base_score") == "Riboloop-100M-Base"
    assert strip_score_suffix("Riboloop-100M-Base") == "Riboloop-100M-Base"


def test_coverage_summary_reports_incompleteness() -> None:
    """Coverage is complete only when every expected cell is measured."""
    complete = coverage_summary(_table(), expected_assays=5)
    assert complete["ready_cells"] == complete["expected_cells"] == 10
    assert complete["complete"] is True

    partial = coverage_summary(_table(with_gap=True), expected_assays=5)
    assert partial["complete"] is False
    assert partial["ready_cells"] < partial["expected_cells"]


def test_write_tables_emits_every_artifact(tmp_path: Path) -> None:
    """All CSV, Markdown, and summary artifacts are written."""
    written = write_tables(_table(), tmp_path, expected_assays=5, provenance={"suite": "test"})
    assert set(written) == {"assay_level", "by_rna_type", "by_depth", "markdown", "summary"}
    for path in written.values():
        assert path.is_file() and path.stat().st_size > 0
    assert "Spearman by RNA type" in written["markdown"].read_text(encoding="utf-8")
