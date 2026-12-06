"""Metric conventions and aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riboloop_bench.rnagym.metrics import (
    RNA_TYPES,
    aggregate_by_depth,
    aggregate_by_rna_type,
    annotate_depth,
    assay_level_table,
    calculate_metrics,
    score_assay,
)


def test_metrics_are_sign_agnostic() -> None:
    """Negating a model's scores leaves all three metrics unchanged."""
    assay = np.array([0.1, 0.4, 0.2, 0.9, 0.5, 0.7])
    model = np.array([-1.0, 0.5, -0.7, 2.0, 0.1, 1.2])
    forward = calculate_metrics(assay, model)
    reversed_ = calculate_metrics(assay, -model)
    assert forward.spearman == reversed_.spearman
    assert np.isclose(forward.auc, reversed_.auc)
    assert np.isclose(forward.mcc, reversed_.mcc)


def test_perfect_ranking_scores_one() -> None:
    """A perfectly ordered scorer reaches unity on Spearman and AUC."""
    assay = np.array([1.0, 2.0, 3.0, 4.0])
    metrics = calculate_metrics(assay, assay)
    assert np.isclose(metrics.spearman, 1.0)
    assert np.isclose(metrics.auc, 1.0)


def test_constant_scores_degrade_to_nan_without_raising() -> None:
    """A constant scorer yields NaN rather than an exception."""
    metrics = calculate_metrics(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0]))
    assert np.isnan(metrics.spearman)


def test_score_assay_drops_missing_rows_only() -> None:
    """Rows without a score are dropped; the rest still count."""
    frame = pd.DataFrame({"mutant": ["A1G", "A2G", "A3G"], "DMS_score": [0.1, 0.5, 0.9], "m_score": [1.0, np.nan, 3.0]})
    metrics = score_assay(frame, "m_score")
    assert metrics.variants == 2
    assert score_assay(frame, "absent_score").variants == 0


def test_annotate_depth_counts_commas() -> None:
    """Depth is single for one substitution and multiple otherwise."""
    frame = pd.DataFrame({"mutant": ["A1G", "A1G,C2U", "A1G,C2U,G3A"]})
    annotated = annotate_depth(frame)
    assert annotated["Depth"].tolist() == ["single", "multiple", "multiple"]
    assert annotated["mutation_count"].tolist() == [1, 2, 3]


def _synthetic_table() -> pd.DataFrame:
    generator = np.random.default_rng(7)
    frames = {}
    types = {}
    for index, rna_type in enumerate(RNA_TYPES):
        for replicate in range(2):
            name = f"{rna_type}_{replicate}"
            size = 40
            assay = generator.normal(size=size)
            frames[name] = pd.DataFrame(
                {
                    "mutant": [
                        f"A{position + 1}G" if position % 3 else f"A{position + 1}G,C2U" for position in range(size)
                    ],
                    "DMS_score": assay,
                    "alpha_score": assay + generator.normal(scale=0.4, size=size) + index * 0.01,
                    "beta_score": generator.normal(size=size),
                }
            )
            types[name] = rna_type
    return assay_level_table(frames, types, ["alpha_score", "beta_score"])


def test_headline_is_a_macro_average_over_types() -> None:
    """`All` is the mean of the five type means, not the mean over all assays."""
    table = _synthetic_table()
    aggregate = aggregate_by_rna_type(table)
    row = aggregate[aggregate["Model"] == "alpha_score"].iloc[0]
    type_means = [row[f"Spearman_{rna_type}_Mean"] for rna_type in RNA_TYPES]
    assert np.isclose(row["Spearman_All_Mean"], float(np.mean(type_means)))


def test_informative_model_outranks_noise() -> None:
    """A scorer correlated with the assay beats an uncorrelated one."""
    aggregate = aggregate_by_rna_type(_synthetic_table())
    alpha = aggregate[aggregate["Model"] == "alpha_score"].iloc[0]["Spearman_All_Mean"]
    beta = aggregate[aggregate["Model"] == "beta_score"].iloc[0]["Spearman_All_Mean"]
    assert alpha > beta


def test_depth_all_is_the_mean_of_the_two_depth_means() -> None:
    """The depth `All` row averages the two strata, not the pooled variants."""
    aggregate = aggregate_by_depth(_synthetic_table())
    for model in ("alpha_score", "beta_score"):
        rows = aggregate[aggregate["Model"] == model].set_index("Depth")
        expected = float(np.nanmean([rows.loc["single", "Spearman_Mean"], rows.loc["multiple", "Spearman_Mean"]]))
        assert np.isclose(rows.loc["All", "Spearman_Mean"], expected)
