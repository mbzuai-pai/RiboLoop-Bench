"""Recompute strict per-RNA scores and append our models to the released paper tables.

Scores are recomputed from each unit's ``preds_*.csv`` against its saved test partition with
exact base-pair matching (an RNA with no reference and no predicted pairs scores 1). Rankings use
the median over RNAs, as in the paper, against the released ``results/*/scores.csv`` of the
upstream checkout. Outputs:

- ``per_rna_scores.csv``: per-RNA recall, precision and F1 on the four main tracks;
- ``archiveii_family_scores.csv``: the same for the nine family holdouts;
- ``leaderboard.csv`` and ``archiveii_family_leaderboard.csv``: the paper's rows and yours, ranked.

With ``--tracks stacked`` (or ``all``) the optional ``stacked-<level>`` units are scored into
``stacked_per_rna_scores.csv`` and ``stacked_leaderboard.csv``, apart from the released tables.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from riboloop_bench.folding.config import (
    FAMILIES,
    FAMILY_LEADERBOARD,
    FAMILY_SCORES,
    LEADERBOARD,
    MODELS,
    PER_RNA_SCORES,
    STACKED_UNITS,
)
from riboloop_bench.folding.upstream import require_upstream

#: Released per-RNA paper scores, relative to the upstream root.
PAPER_SCORES = {
    "ArchiveII-kfold": "results/ArchiveII_kfold/scores.csv",
    "bpRNA": "results/bpRNA/scores.csv",
    "bpRNA-new": "results/bpRNA_new/scores.csv",
    "PDB-RNA": "results/PDB-RNA/scores.csv",
}
PAPER_FAMILY_SCORES = "results/ArchiveII_famfold/all_famfold.csv"
#: Track name of each optional stacked unit in the scores.
STACKED_TRACKS = {unit: "Stacked-" + unit.removeprefix("stacked-") for unit in STACKED_UNITS}


def strict_scores(reference: list[list[int]], prediction: list[list[int]]) -> tuple[float, float, float]:
    """Return strict ``(recall, precision, F1)`` for one RNA from its base-pair lists."""
    if not reference and not prediction:
        return 1.0, 1.0, 1.0
    reference_hits = sum(pair in prediction for pair in reference)
    prediction_hits = sum(pair in reference for pair in prediction)
    recall = reference_hits / len(reference) if reference else 0.0
    precision = prediction_hits / len(prediction) if prediction else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return recall, precision, f1


def score_predictions(reference_path: Path, prediction_path: Path, model: str, track: str) -> Any:
    """Score one prediction file against its reference partition.

    Raises:
        ValueError: If the two files do not contain the same IDs.
    """
    reference = pd.read_csv(reference_path, index_col="id")
    prediction = pd.read_csv(prediction_path, index_col="id")
    if set(reference.index) != set(prediction.index):
        raise ValueError(f"ID mismatch: {reference_path} vs {prediction_path}")
    rows = []
    for sequence_id, row in reference.iterrows():
        recall, precision, f1 = strict_scores(
            json.loads(row.base_pairs),
            json.loads(prediction.loc[sequence_id].base_pairs),
        )
        rows.append(
            {
                "id": sequence_id,
                "track": track,
                "model": model,
                "recall": recall,
                "precision": precision,
                "F1": f1,
            }
        )
    return pd.DataFrame(rows)


def collect_model(run_dir: Path, model: str) -> tuple[Any, Any]:
    """Score every unit of one model; return ``(main_track_scores, family_scores)``."""
    main_scores = []
    family = []
    for fold in range(5):
        unit = run_dir / model / "archiveii-kfold" / f"fold-{fold}"
        main_scores.append(
            score_predictions(unit / "partitions/test.csv", unit / "preds_test.csv", model, "ArchiveII-kfold")
        )
    for held_out in FAMILIES:
        unit = run_dir / model / "archiveii-famfold" / f"fold-{held_out}"
        scored = score_predictions(unit / "partitions/test.csv", unit / "preds_test.csv", model, "ArchiveII-famfold")
        scored["family"] = held_out
        family.append(scored)
    bprna = run_dir / model / "bprna"
    main_scores.append(score_predictions(bprna / "partitions/ts0.csv", bprna / "preds_ts0.csv", model, "bpRNA"))
    main_scores.append(score_predictions(bprna / "partitions/new.csv", bprna / "preds_new.csv", model, "bpRNA-new"))
    pdb = run_dir / model / "pdb-rna"
    main_scores.append(score_predictions(pdb / "partitions/test.csv", pdb / "preds_test.csv", model, "PDB-RNA"))
    return pd.concat(main_scores, ignore_index=True), pd.concat(family, ignore_index=True)


def collect_stacked(run_dir: Path, model: str) -> Any:
    """Score the two stacked units of one model on their test sequences."""
    scores = []
    for unit, track in STACKED_TRACKS.items():
        directory = run_dir / model / unit
        scores.append(score_predictions(directory / "partitions/test.csv", directory / "preds_test.csv", model, track))
    return pd.concat(scores, ignore_index=True)


def summarize_stacked(run_dir: Path, output_dir: Path, models: Sequence[str] = MODELS) -> Any:
    """Score the stacked units of all models, write the two stacked CSVs and return the leaderboard."""
    scores = pd.concat([collect_stacked(run_dir, model) for model in models], ignore_index=True)
    leaderboard = scores.groupby(["track", "model"]).F1.agg(n="count", median_F1="median", mean_F1="mean").reset_index()
    leaderboard["source"] = "this run"
    leaderboard["rank"] = leaderboard.groupby("track").median_F1.rank(method="min", ascending=False).astype(int)
    leaderboard = leaderboard.sort_values(["track", "rank", "model"])
    output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_dir / "stacked_per_rna_scores.csv", index=False)
    leaderboard.to_csv(output_dir / "stacked_leaderboard.csv", index=False)
    return leaderboard


def paper_leaderboard(upstream: Path | None = None) -> Any:
    """Return per-track count, median and mean F1 of every released paper model."""
    root = require_upstream(upstream)
    rows = []
    for track, relative in PAPER_SCORES.items():
        scores = pd.read_csv(root / relative)
        for model, group in scores.groupby("LLM"):
            rows.append(
                {
                    "track": track,
                    "model": model,
                    "n": len(group),
                    "median_F1": group.F1.median(),
                    "mean_F1": group.F1.mean(),
                    "source": "paper",
                }
            )
    return pd.DataFrame(rows)


def paper_family_leaderboard(upstream: Path | None = None) -> Any:
    """Return per-family count, median and mean F1 of every released paper model."""
    root = require_upstream(upstream)
    paper_family = pd.read_csv(root / PAPER_FAMILY_SCORES)
    paper_family = (
        paper_family.groupby(["fam", "LLM"])
        .F1.agg(n="count", median_F1="median", mean_F1="mean")
        .reset_index()
        .rename(columns={"fam": "family", "LLM": "model"})
    )
    paper_family["source"] = "paper"
    return paper_family


def summarize(run_dir: Path, output_dir: Path, models: Sequence[str] = MODELS, *, upstream: Path | None = None) -> Any:
    """Score all models, merge them into the paper tables and write the four CSVs.

    Args:
        run_dir: Campaign folder (``<run_dir>/<model>/<unit>/...``).
        output_dir: Where to write the CSVs.
        models: Model names to score.
        upstream: Upstream checkout; resolved from the environment when ``None``.

    Returns:
        The merged main-track leaderboard.
    """
    main_parts = []
    family_parts = []
    for model in models:
        main, family = collect_model(run_dir, model)
        main_parts.append(main)
        family_parts.append(family)
    main_scores = pd.concat(main_parts, ignore_index=True)
    family_scores = pd.concat(family_parts, ignore_index=True)

    ours = main_scores.groupby(["track", "model"]).F1.agg(n="count", median_F1="median", mean_F1="mean").reset_index()
    ours["source"] = "this run"
    leaderboard = pd.concat([paper_leaderboard(upstream), ours], ignore_index=True)
    leaderboard["rank"] = leaderboard.groupby("track").median_F1.rank(method="min", ascending=False).astype(int)
    leaderboard = leaderboard.sort_values(["track", "rank", "model"])

    ours_family = (
        family_scores.groupby(["family", "model"]).F1.agg(n="count", median_F1="median", mean_F1="mean").reset_index()
    )
    ours_family["source"] = "this run"
    family_leaderboard = pd.concat([paper_family_leaderboard(upstream), ours_family], ignore_index=True)
    family_leaderboard["rank"] = (
        family_leaderboard.groupby("family").median_F1.rank(method="min", ascending=False).astype(int)
    )
    family_leaderboard = family_leaderboard.sort_values(["family", "rank", "model"])

    output_dir.mkdir(parents=True, exist_ok=True)
    main_scores.to_csv(output_dir / PER_RNA_SCORES, index=False)
    family_scores.to_csv(output_dir / FAMILY_SCORES, index=False)
    leaderboard.to_csv(output_dir / LEADERBOARD, index=False)
    family_leaderboard.to_csv(output_dir / FAMILY_LEADERBOARD, index=False)
    return leaderboard
