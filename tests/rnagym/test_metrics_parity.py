"""Parity of this implementation against the pinned upstream metric code.

These tests import RNAGym's own `performance_fitness` module from the pinned checkout and
require identical numbers on identical inputs. They are the reason an appended row can be
placed beside a published row.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from riboloop_bench.rnagym.metrics import RNA_TYPES, aggregate_by_rna_type, assay_level_table, calculate_metrics

pytestmark = pytest.mark.upstream


def _load_upstream(rnagym_checkout: Path) -> ModuleType:
    path = rnagym_checkout / "fitness/performance_fitness.py"
    if not path.is_file():
        pytest.skip("pinned RNAGym checkout is not initialized")
    spec = importlib.util.spec_from_file_location("rnagym_performance_fitness", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_metric_triple_matches_upstream(rnagym_checkout: Path) -> None:
    """Spearman, AUC, and MCC agree with upstream on random inputs."""
    upstream = _load_upstream(rnagym_checkout)
    generator = np.random.default_rng(11)
    for _ in range(25):
        size = int(generator.integers(20, 120))
        assay = generator.normal(size=size)
        model = assay * generator.normal() + generator.normal(scale=0.7, size=size)
        theirs = upstream.calculate_metrics(assay, model)
        ours = calculate_metrics(assay, model)
        assert np.isclose(ours.spearman, theirs["Spearman"])
        assert np.isclose(ours.auc, theirs["AUC"])
        assert np.isclose(ours.mcc, theirs["MCC"])


def test_per_assay_and_type_aggregation_match_upstream(rnagym_checkout: Path, tmp_path: Path) -> None:
    """Per-assay metrics and the RNA-type macro average agree with upstream end to end."""
    upstream = _load_upstream(rnagym_checkout)
    generator = np.random.default_rng(5)

    combined = tmp_path / "combined"
    combined.mkdir()
    rows = []
    frames = {}
    types = {}
    for rna_type in RNA_TYPES:
        for replicate in range(2):
            dms_id = f"{rna_type}_{replicate}".replace("-", "_")
            size = 50
            assay = generator.normal(size=size)
            frame = pd.DataFrame(
                {
                    "mutant": [f"A{position + 1}G" for position in range(size)],
                    "DMS_score": assay,
                    "alpha_score": assay + generator.normal(scale=0.5, size=size),
                    "beta_score": generator.normal(size=size),
                }
            )
            frame.to_csv(combined / f"{dms_id}.csv", index=False)
            frames[dms_id] = frame
            types[dms_id] = rna_type
            rows.append({"DMS_ID": dms_id, "RNA_TYPE": rna_type})

    reference = pd.DataFrame(rows)
    score_columns = ["alpha_score", "beta_score"]
    theirs = upstream.analyze_datasets(reference.copy(), str(combined), score_columns)
    theirs_type = upstream.calculate_RNA_types_averages_with_se(theirs, list(RNA_TYPES), score_columns, False)

    ours = assay_level_table(frames, types, score_columns, strata=("overall",))
    ours_type = aggregate_by_rna_type(ours)

    for _, their_row in theirs.iterrows():
        for model in score_columns:
            our_cell = ours[(ours["DMS_ID"] == their_row["DMS_ID"]) & (ours["Model"] == model)].iloc[0]
            assert np.isclose(our_cell["Spearman"], their_row[f"Spearman_{model}"])
            assert np.isclose(our_cell["AUC"], their_row[f"AUC_{model}"])
            assert np.isclose(our_cell["MCC"], their_row[f"MCC_{model}"])

    for model in score_columns:
        their_row = theirs_type[theirs_type["Model"] == model].iloc[0]
        our_row = ours_type[ours_type["Model"] == model].iloc[0]
        for metric in ("Spearman", "AUC", "MCC"):
            assert np.isclose(our_row[f"{metric}_All_Mean"], their_row[f"{metric}_All_Mean"])
            for rna_type in RNA_TYPES:
                assert np.isclose(our_row[f"{metric}_{rna_type}_Mean"], their_row[f"{metric}_{rna_type}_Mean"])
