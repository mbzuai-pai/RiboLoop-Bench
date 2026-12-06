"""Independent re-verification of RNA-LLM Folding campaign outputs.

The RNA-LLM Folding protocol trains 16 frozen-encoder predictor heads per model (ArchiveII random
5-fold, nine ArchiveII family hold-outs, bpRNA, PDB-RNA) and writes 17 prediction files (bpRNA has
TS0 and bpRNA-new). These helpers re-derive every strict per-RNA score from the released data and
the saved predictions, without importing the production scorer, and compare against the saved
per-RNA tables and leaderboards to ``1e-12``.

Strict F1 is computed on sets of 1-based base pairs: ``TP = |gold & pred|``,
``recall = TP / |gold|``, ``precision = TP / |pred|``, ``F1 = 2 TP / (|gold| + |pred|)``; both
empty scores 1 and any other empty denominator scores 0.

Two checks:

* :func:`check_embeddings` -- the gate on the frozen HDF5 embeddings before the heads are trained;
* :func:`verify_campaign` -- a finished run on the machine that produced it: head logs, metrics,
  weights and predictions of one or several models.

All checks raise :class:`VerificationError` (an ``AssertionError`` that is not stripped by
``python -O``).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riboloop_bench.folding.config import (
    FAMILY_LEADERBOARD,
    FAMILY_SCORES,
    LEADERBOARD,
    PER_RNA_SCORES,
    summary_file,
)

DATASETS: dict[str, int] = {"ArchiveII": 3864, "bpRNA": 18820, "PDB-RNA": 203}
"""Released folding tables and their row counts."""

FAMILIES = ("16s", "23s", "5s", "RNaseP", "grp1", "srp", "tRNA", "telomerase", "tmRNA")
"""ArchiveII family hold-outs, alphabetical."""

FAMILIES_RUN_ORDER = ("5s", "tmRNA", "tRNA", "srp", "grp1", "RNaseP", "23s", "telomerase", "16s")
"""The same nine families in the campaign's scheduling order (iteration order only)."""

SPLIT_FILES = {
    "archiveii-kfold": "ArchiveII_kfold",
    "archiveii-famfold": "ArchiveII_famfold",
    "bprna": "bpRNA",
    "pdb-rna": "PDB-RNA",
}
MAIN_TRACK_COUNTS = {"ArchiveII-kfold": 3864, "PDB-RNA": 62, "bpRNA": 1305, "bpRNA-new": 5401}
UNITS_PER_MODEL = 16
PREDICTIONS_PER_MODEL = 17
MAIN_ROWS_PER_MODEL = 10632
FAMILY_ROWS_PER_MODEL = 3864
SCORE_COLUMNS = ["recall", "precision", "F1"]

DEFAULT_HEAD_LOG_MARKERS = ("Random seed: 42", "with device cuda:", "Starting epoch 15")
DEFAULT_TEST_LOG_MARKERS = ("Random seed: 42", "with device cuda:")


class VerificationError(AssertionError):
    """A verification check failed."""


def ensure(condition: object, message: object = "verification failed") -> None:
    """Raise :class:`VerificationError` unless ``condition`` is truthy."""
    if not condition:
        raise VerificationError(message)


# --------------------------------------------------------------------------------------------
# Strict scoring
# --------------------------------------------------------------------------------------------


def strict_scores(
    reference: Sequence[Sequence[int]], prediction: Sequence[Sequence[int]]
) -> tuple[float, float, float]:
    """Strict ``(recall, precision, F1)`` of one RNA from lists of base pairs.

    Raises:
        VerificationError: if either list contains a duplicate pair.
    """
    gold = {tuple(pair) for pair in reference}
    pred = {tuple(pair) for pair in prediction}
    ensure(len(gold) == len(reference) and len(pred) == len(prediction), "Duplicate base pairs")
    if not gold and not pred:
        return 1.0, 1.0, 1.0
    hits = len(gold & pred)
    recall = hits / len(gold) if gold else 0.0
    precision = hits / len(pred) if pred else 0.0
    return recall, precision, 2 * hits / (len(gold) + len(pred))


def pairs_in_bounds(pairs: Iterable[Sequence[int]], length: int) -> bool:
    """Every pair is 1-based, within ``length`` and not self-paired (order not required)."""
    return all(1 <= a <= length and 1 <= b <= length and a != b for a, b in pairs)


def pair_set(row: Mapping[str, str]) -> set[tuple[int, int]]:
    """Strictly validated pair set of a CSV row with ``id``, ``sequence`` and JSON ``base_pairs``.

    Each pair must be two integers with ``1 <= i < j <= len(sequence)`` and no pair may repeat.
    """
    pairs = json.loads(row["base_pairs"])
    ensure(
        all(
            len(pair) == 2
            and all(isinstance(position, int) and not isinstance(position, bool) for position in pair)
            and 1 <= pair[0] < pair[1] <= len(row["sequence"])
            for pair in pairs
        ),
        f"Invalid pairs: {row['id']}",
    )
    result = {(int(a), int(b)) for a, b in pairs}
    ensure(len(result) == len(pairs), f"Duplicate pairs: {row['id']}")
    return result


def strict_scores_from_sets(gold: set[tuple[int, int]], pairs: set[tuple[int, int]]) -> tuple[float, float, float]:
    """Strict ``(recall, precision, F1)`` from two already validated pair sets."""
    hits = len(gold.intersection(pairs))
    if not gold and not pairs:
        return 1.0, 1.0, 1.0
    recall = hits / len(gold) if gold else 0.0
    precision = hits / len(pairs) if pairs else 0.0
    return recall, precision, 2 * hits / (len(gold) + len(pairs))


# --------------------------------------------------------------------------------------------
# Units and splits
# --------------------------------------------------------------------------------------------


def read_table(path: Path) -> pd.DataFrame:
    """CSV with ``id`` kept as string."""
    return pd.read_csv(path, dtype={"id": str})


def folding_units() -> list[tuple[str, str | None]]:
    """The 16 ``(unit, fold)`` predictor units of one model."""
    units: list[tuple[str, str | None]] = [("archiveii-kfold", str(i)) for i in range(5)]
    units += [("archiveii-famfold", family) for family in FAMILIES_RUN_ORDER]
    units += [("bprna", None), ("pdb-rna", None)]
    return units


def unit_dataset(unit: str) -> str:
    """Released table a unit trains and tests on."""
    return "ArchiveII" if unit.startswith("archiveii") else ("bpRNA" if unit == "bprna" else "PDB-RNA")


def unit_directory(outputs: Path, model: str, unit: str, fold: str | None) -> Path:
    """``<outputs>/<model>/<unit>[/fold-<fold>]``."""
    path = outputs / model / unit
    return path / f"fold-{fold}" if fold is not None else path


def unit_split(unit: str, fold: str | None, split: pd.DataFrame) -> tuple[set[str], list[tuple[str, str, set[str]]]]:
    """Training IDs and ``[(prediction name, track, test IDs), ...]`` of one unit.

    ``split`` is the unit's released split table indexed by ``id``. ArchiveII training is every
    non-test row of the fold (train + valid); bpRNA trains on TR0 + VL0 and tests TS0 and ``new``.
    """
    if unit.startswith("archiveii"):
        chosen = split[split.fold.astype(str) == str(fold)]
        train_ids = set(chosen[chosen.partition != "test"].index)
        track = "ArchiveII-kfold" if unit.endswith("kfold") else "ArchiveII-famfold"
        return train_ids, [("test", track, set(chosen[chosen.partition == "test"].index))]
    if unit == "bprna":
        train_ids = set(split[split.partition.isin(["TR0", "VL0"])].index)
        return train_ids, [
            ("ts0", "bpRNA", set(split[split.partition == "TS0"].index)),
            ("new", "bpRNA-new", set(split[split.partition == "new"].index)),
        ]
    train_ids = set(split[split.partition == "train"].index)
    return train_ids, [("test", "PDB-RNA", set(split[split.partition == "test"].index))]


def load_released(data_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Released tables (indexed by ``id``) and split tables keyed by unit."""
    data = {name: read_table(data_dir / f"{name}.csv").set_index("id") for name in DATASETS}
    splits = {unit: read_table(data_dir / f"{name}_splits.csv").set_index("id") for unit, name in SPLIT_FILES.items()}
    return data, splits


# --------------------------------------------------------------------------------------------
# In-job / rerun verifier
# --------------------------------------------------------------------------------------------


def check_head_files(path: Path, hidden_size: int | None, log_markers: Sequence[str]) -> None:
    """Training log markers, 15 finite metric rows, finite weights (and input width if given)."""
    import torch

    if log_markers:
        train_log = (path / "log.txt").read_text()
        for marker in log_markers:
            ensure(marker in train_log, (path, marker))
    metrics = read_table(path / "metrics.csv")
    ensure(len(metrics) == 15 and np.isfinite(metrics.select_dtypes("number").to_numpy()).all(), path)
    weights = torch.load(path / "weights.pmt", map_location="cpu", weights_only=True)
    ensure(weights and all(torch.isfinite(value).all() for value in weights.values()), path)
    if hidden_size is not None:
        ensure(tuple(weights["linear_in.weight"].shape) == (32, hidden_size), path)


def score_unit(
    path: Path,
    model: str,
    unit: str,
    fold: str | None,
    master: pd.DataFrame,
    split: pd.DataFrame,
    test_log_markers: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Validate one unit's partitions and predictions and re-score every test RNA.

    Returns:
        ``(main_rows, family_rows, n_prediction_files)``.
    """
    train_ids, tests = unit_split(unit, fold, split)
    train = read_table(path / "partitions/train.csv")
    ensure(train.id.is_unique and set(train.id) == train_ids, path)
    main_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    for name, track, expected_ids in tests:
        if test_log_markers:
            test_log = (path / f"log-{name}.txt").read_text()
            for marker in test_log_markers:
                ensure(marker in test_log, (path, name, marker))
        reference = read_table(path / "partitions" / f"{name}.csv").set_index("id")
        prediction = read_table(path / f"preds_{name}.csv").set_index("id")
        ensure(reference.index.is_unique and prediction.index.is_unique, path)
        ensure(set(reference.index) == set(prediction.index) == expected_ids, path)
        ensure(not train_ids & expected_ids, path)
        for seq_id, row in reference.iterrows():
            ensure(row.sequence == master.loc[seq_id].sequence == prediction.loc[seq_id].sequence, (path, seq_id))
            gold = json.loads(row.base_pairs)
            ensure(gold == json.loads(master.loc[seq_id].base_pairs), (path, seq_id))
            pred = json.loads(prediction.loc[seq_id].base_pairs)
            ensure(pairs_in_bounds(pred, len(row.sequence)), (path, seq_id, "pair bounds"))
            recall, precision, f1 = strict_scores(gold, pred)
            record: dict[str, Any] = {
                "id": seq_id,
                "model": model,
                "track": track,
                "recall": recall,
                "precision": precision,
                "F1": f1,
            }
            if unit == "archiveii-famfold":
                record["family"] = fold
                family_rows.append(record)
            else:
                main_rows.append(record)
    return main_rows, family_rows, len(tests)


def compare_scores(expected: pd.DataFrame, saved: pd.DataFrame, keys: list[str]) -> float:
    """Saved per-RNA recall/precision/F1 must equal the recomputation to ``1e-12``; returns max error."""
    ensure(not expected.duplicated(keys).any() and not saved.duplicated(keys).any(), keys)
    a = expected.set_index(keys).sort_index()
    b = saved.set_index(keys).sort_index()
    ensure(a.index.equals(b.index), f"scored keys differ ({keys})")
    np.testing.assert_allclose(a[SCORE_COLUMNS], b[SCORE_COLUMNS], rtol=0, atol=1e-12)
    return float(np.max(np.abs(a[SCORE_COLUMNS].to_numpy() - b[SCORE_COLUMNS].to_numpy()), initial=0.0))


def compare_leaderboard(expected: pd.DataFrame, saved: pd.DataFrame, keys: list[str]) -> float:
    """``this run`` leaderboard rows must equal the recomputed count/median/mean to ``1e-12``."""
    grouped = expected.groupby(keys).F1.agg(n="count", median_F1="median", mean_F1="mean").sort_index()
    table = saved[saved.source == "this run"].set_index(keys).sort_index()
    ensure(grouped.index.equals(table.index), f"leaderboard groups differ ({keys})")
    np.testing.assert_allclose(grouped, table[grouped.columns], rtol=0, atol=1e-12)
    return float(
        np.max(np.abs(grouped.to_numpy(dtype=float) - table[grouped.columns].to_numpy(dtype=float)), initial=0.0)
    )


@dataclass
class CampaignResult:
    """Outcome of :func:`verify_campaign`."""

    models: list[str]
    units: int
    predictions: int
    main_scores: pd.DataFrame
    family_scores: pd.DataFrame
    max_main_error: float
    max_family_error: float

    @property
    def family_macro(self) -> float:
        """Mean of the nine family median F1 values (of the first model)."""
        first = self.family_scores[self.family_scores.model == self.models[0]]
        return float(first.groupby("family").F1.median().mean())


def verify_campaign(
    data_dir: Path,
    run_root: Path,
    models: Sequence[str],
    *,
    hidden_size: int | None = None,
    head_log_markers: Sequence[str] = DEFAULT_HEAD_LOG_MARKERS,
    test_log_markers: Sequence[str] = DEFAULT_TEST_LOG_MARKERS,
) -> CampaignResult:
    """Re-score every unit of ``models`` under ``<run_root>/outputs`` and check ``<run_root>/summary``.

    Args:
        data_dir: Directory with the released ``ArchiveII.csv``, ``bpRNA.csv``, ``PDB-RNA.csv``
            and their ``*_splits.csv``.
        run_root: Campaign root with ``outputs/<model>/...`` and ``summary/``.
        models: Models whose heads (logs, metrics, weights) and predictions are checked and re-scored.
        hidden_size: Expected encoder width at ``linear_in.weight`` (skipped when ``None``).
        head_log_markers: Strings required in each head's ``log.txt``.
        test_log_markers: Strings required in each ``log-<test>.txt`` (empty disables).
    """
    data, splits = load_released(data_dir)
    main_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    checked_units = checked_predictions = 0
    for model in models:
        for unit, fold in folding_units():
            path = unit_directory(run_root / "outputs", model, unit, fold)
            check_head_files(path, hidden_size, head_log_markers)
            m, f, n = score_unit(path, model, unit, fold, data[unit_dataset(unit)], splits[unit], test_log_markers)
            main_rows += m
            family_rows += f
            checked_units += 1
            checked_predictions += n
    n_models = len(models)
    ensure(
        (checked_units, checked_predictions) == (UNITS_PER_MODEL * n_models, PREDICTIONS_PER_MODEL * n_models),
        (checked_units, checked_predictions),
    )
    main_scores, family_scores = pd.DataFrame(main_rows), pd.DataFrame(family_rows)
    ensure(
        len(main_scores) == MAIN_ROWS_PER_MODEL * n_models and len(family_scores) == FAMILY_ROWS_PER_MODEL * n_models,
        (len(main_scores), len(family_scores)),
    )
    summary = run_root / "summary"
    main_error = compare_scores(
        main_scores, read_table(summary_file(summary, PER_RNA_SCORES)), ["model", "track", "id"]
    )
    family_error = compare_scores(
        family_scores, read_table(summary_file(summary, FAMILY_SCORES)), ["model", "family", "id"]
    )
    compare_leaderboard(main_scores, pd.read_csv(summary_file(summary, LEADERBOARD)), ["model", "track"])
    compare_leaderboard(family_scores, pd.read_csv(summary_file(summary, FAMILY_LEADERBOARD)), ["model", "family"])
    return CampaignResult(
        models=list(models),
        units=checked_units,
        predictions=checked_predictions,
        main_scores=main_scores,
        family_scores=family_scores,
        max_main_error=main_error,
        max_family_error=family_error,
    )


# --------------------------------------------------------------------------------------------
# Embedding gate
# --------------------------------------------------------------------------------------------


def check_embedding_file(h5_path: Path, sequences: Mapping[str, str], hidden_size: int) -> None:
    """Every ID present (and nothing else), shape ``(len(seq), hidden)``, float32 and finite.

    This repeats ``riboloop_bench.folding.embedding_io.verify_embeddings`` on purpose: the gate stays independent of
    the code that wrote the files, and reads the IDs and sequences from the released CSVs itself.
    """
    import h5py

    with h5py.File(h5_path, "r") as handle:
        ensure(set(handle) == set(sequences), h5_path)
        for seq_id, sequence in sequences.items():
            array = handle[seq_id]
            ensure(array.shape == (len(sequence), hidden_size), (h5_path, seq_id, array.shape))
            ensure(array.dtype == np.float32, (h5_path, seq_id, array.dtype))
            ensure(np.isfinite(array[()]).all(), (h5_path, seq_id))


def released_sequences(data_dir: Path, dataset: str, expected: int) -> dict[str, str]:
    """``id -> sequence`` of one released table, which must have ``expected`` rows with unique IDs."""
    with (data_dir / f"{dataset}.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    ensure(len(rows) == expected and len({row["id"] for row in rows}) == expected, (dataset, len(rows)))
    return {row["id"]: row["sequence"] for row in rows}


def check_embeddings(data_dir: Path, embeddings_dir: Path, model: str, hidden_size: int) -> list[str]:
    """Check ``<embeddings_dir>/<model>_<dataset>.h5`` for all three datasets; returns PASS lines."""
    lines = []
    for dataset, expected in DATASETS.items():
        check_embedding_file(
            embeddings_dir / f"{model}_{dataset}.h5", released_sequences(data_dir, dataset, expected), hidden_size
        )
        lines.append(
            f"FOLDING_INPUT_PASS dataset={dataset} sequences={expected} "
            f"hidden_size={hidden_size} all_ids_shapes_dtype_finite=True"
        )
    return lines
