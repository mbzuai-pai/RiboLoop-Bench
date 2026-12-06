"""Protocol-parity implementation of the RNAGym zero-shot fitness metrics.

Every formula in this module reproduces `fitness/performance_fitness.py` of the pinned
RNAGym checkout. The upstream conventions are deliberately preserved, including the
sign-agnostic reductions that make a scorer's polarity irrelevant:

- `Spearman` is the absolute value of the Spearman rank correlation;
- `AUC` is `max(auc, 1 - auc)` after binarizing the assay at its own median;
- `MCC` is the absolute value of Matthews' correlation after binarizing both the assay
  and the model score at their own medians;
- an RNA-type average is the unweighted mean over that type's assays, and `All` is the
  unweighted mean of the per-type means, not the mean over all assays.

Reproducing these choices exactly is what makes an appended RiboLoop row comparable with
a published RNAGym row, so they must not be "improved" here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import matthews_corrcoef, roc_auc_score

METRICS: tuple[str, ...] = ("Spearman", "AUC", "MCC")
"""Metric names, ordered as upstream writes them."""

DEPTHS: tuple[str, ...] = ("single", "multiple")
"""Mutation-depth strata, ordered as upstream writes them."""

RNA_TYPES: tuple[str, ...] = ("mRNA-splicing", "mRNA-coding", "tRNA", "Aptamer", "Ribozyme")
"""The five RNA types of the upstream aggregation, in upstream order."""

MUTANT_COLUMN = "mutant"
ASSAY_SCORE_COLUMN = "DMS_score"
DEPTH_COLUMN = "Depth"


class MetricError(ValueError):
    """Raised when a metric cannot be computed from the provided evidence."""


@dataclass(frozen=True)
class AssayMetrics:
    """Metrics of one model on one assay stratum."""

    spearman: float
    auc: float
    mcc: float
    variants: int


NAN_METRICS = AssayMetrics(spearman=float("nan"), auc=float("nan"), mcc=float("nan"), variants=0)


def calculate_metrics(
    assay_scores: Sequence[float] | np.ndarray, model_scores: Sequence[float] | np.ndarray
) -> AssayMetrics:
    """Compute the sign-agnostic Spearman/AUC/MCC triple for one assay stratum.

    Args:
        assay_scores: Experimental fitness values.
        model_scores: Model scores aligned elementwise with ``assay_scores``.

    Returns:
        The metric triple. Degenerate strata yield NaN metrics rather than an exception,
        matching upstream behaviour for single-class or constant inputs.
    """
    assay = np.asarray(assay_scores, dtype=float)
    model = np.asarray(model_scores, dtype=float)
    if assay.shape != model.shape:
        raise MetricError(f"assay/model score length mismatch: {assay.shape} vs {model.shape}")
    if assay.size == 0:
        return NAN_METRICS

    labels = (assay > np.median(assay)).astype(int)
    try:
        spearman = float(stats.spearmanr(assay, model).correlation)
        auc = float(roc_auc_score(y_true=labels, y_score=model))
        mcc = float(matthews_corrcoef(y_true=labels, y_pred=(model > np.median(model)).astype(int)))
    except ValueError:
        return AssayMetrics(spearman=float("nan"), auc=float("nan"), mcc=float("nan"), variants=int(assay.size))

    return AssayMetrics(
        spearman=abs(spearman),
        auc=max(auc, 1.0 - auc),
        mcc=abs(mcc),
        variants=int(assay.size),
    )


def annotate_depth(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` carrying upstream's mutation-count and depth columns.

    A variant is ``single`` when its ``mutant`` field holds exactly one comma-separated
    substitution and ``multiple`` otherwise.
    """
    if MUTANT_COLUMN not in frame.columns:
        raise MetricError(f"assay frame is missing the '{MUTANT_COLUMN}' column")
    annotated = frame.copy()
    mutants = annotated[MUTANT_COLUMN].astype(str)
    annotated["mutation_count"] = mutants.apply(lambda value: len(value.split(",")))
    annotated[DEPTH_COLUMN] = np.where(annotated["mutation_count"] == 1, "single", "multiple")
    return annotated


def score_assay(frame: pd.DataFrame, score_column: str, *, assay_column: str = ASSAY_SCORE_COLUMN) -> AssayMetrics:
    """Compute one model's metrics on one assay frame.

    Upstream drops rows without a ``mutant`` label (the wild-type row, when present) and
    then drops rows where either the assay value or this model's score is missing.
    """
    if score_column not in frame.columns:
        return NAN_METRICS
    usable = frame.dropna(subset=[MUTANT_COLUMN]).dropna(subset=[assay_column, score_column])
    if usable.empty:
        return NAN_METRICS
    return calculate_metrics(usable[assay_column].to_numpy(dtype=float), usable[score_column].to_numpy(dtype=float))


def assay_level_table(
    assay_frames: dict[str, pd.DataFrame],
    rna_types: dict[str, str],
    score_columns: Sequence[str],
    *,
    strata: Iterable[str] = ("overall", *DEPTHS),
) -> pd.DataFrame:
    """Build the tidy per-assay metric table that every aggregation consumes.

    Args:
        assay_frames: Combined per-assay frames keyed by ``DMS_ID``.
        rna_types: ``DMS_ID`` to ``RNA_TYPE`` mapping from the reference sheet.
        score_columns: Model score column names to evaluate.
        strata: Which strata to emit; ``overall`` uses every variant.

    Returns:
        One row per (assay, model, stratum) with the three metrics and the variant count.
    """
    strata = tuple(strata)
    rows: list[dict[str, object]] = []
    for dms_id, frame in assay_frames.items():
        annotated = annotate_depth(frame)
        for stratum in strata:
            subset = annotated if stratum == "overall" else annotated[annotated[DEPTH_COLUMN] == stratum]
            for model in score_columns:
                metrics = score_assay(subset, model)
                rows.append(
                    {
                        "DMS_ID": dms_id,
                        "RNA_TYPE": rna_types.get(dms_id, ""),
                        "Model": model,
                        "Depth": stratum,
                        "Spearman": metrics.spearman,
                        "AUC": metrics.auc,
                        "MCC": metrics.mcc,
                        "variants": metrics.variants,
                    }
                )
    return pd.DataFrame(rows, columns=["DMS_ID", "RNA_TYPE", "Model", "Depth", "Spearman", "AUC", "MCC", "variants"])


def aggregate_by_rna_type(
    assay_table: pd.DataFrame,
    *,
    rna_types: Sequence[str] = RNA_TYPES,
    depth: str = "overall",
) -> pd.DataFrame:
    """Average per-assay metrics within each RNA type, then macro-average into ``All``.

    ``All`` is the unweighted mean of the per-type means, so a three-assay type weighs as
    much as a thirty-seven-assay type. This is the upstream convention.

    A type with no usable assay makes ``All`` NaN rather than being skipped, which is also
    upstream behaviour. Averaging over the surviving types instead would hand a model that
    covers four of the five types a headline number that looks comparable with a model that
    covers all five.
    """
    stratum = assay_table[assay_table["Depth"] == depth]
    rows: list[dict[str, object]] = []
    for model, model_rows in stratum.groupby("Model", sort=False):
        record: dict[str, object] = {"Model": model, "Depth": depth}
        for metric in METRICS:
            type_means: list[float] = []
            for rna_type in rna_types:
                values = model_rows[model_rows["RNA_TYPE"] == rna_type][metric].dropna()
                mean = float(values.mean()) if len(values) else float("nan")
                record[f"{metric}_{rna_type}_Mean"] = mean
                record[f"{metric}_{rna_type}_N"] = int(len(values))
                type_means.append(mean)
            record[f"{metric}_All_Mean"] = float(np.mean(type_means)) if type_means else float("nan")
        rows.append(record)
    return pd.DataFrame(rows)


def aggregate_by_depth(assay_table: pd.DataFrame) -> pd.DataFrame:
    """Average per-assay metrics within each mutation-depth stratum.

    Upstream's ``All`` row is the mean of the ``single`` and ``multiple`` means, which is
    not the mean over all variants.
    """
    rows: list[dict[str, object]] = []
    for model, model_rows in assay_table.groupby("Model", sort=False):
        means: dict[str, dict[str, float]] = {}
        for depth in DEPTHS:
            depth_rows = model_rows[model_rows["Depth"] == depth]
            means[depth] = {
                metric: float(np.nanmean(depth_rows[metric])) if len(depth_rows) else float("nan") for metric in METRICS
            }
        means["All"] = {
            metric: float(np.nanmean([means["single"][metric], means["multiple"][metric]])) for metric in METRICS
        }
        for depth in (*DEPTHS, "All"):
            rows.append({"Depth": depth, "Model": model, **{f"{m}_Mean": means[depth][m] for m in METRICS}})
    return pd.DataFrame(rows).sort_values(["Depth", "Model"], kind="stable").reset_index(drop=True)
