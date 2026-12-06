"""Released RNA-Scope metric conventions, and the re-check of saved predictions against them."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score

from riboloop_bench.rnascope.tasks import CLASSIFICATION_KINDS, TASKS, evaluation_groups, target


def targets(rows: list[dict[str, Any]], indices: list[int], kind: str) -> np.ndarray[Any, Any]:
    """Released targets of ``rows[indices]``: class indices as int64, everything else as float32."""
    return np.array(
        [target(rows[i], kind) for i in indices], dtype=np.int64 if kind in CLASSIFICATION_KINDS else np.float32
    )


def prediction_metrics(kind: str, truth: Any, logits: Any) -> dict[str, float]:
    """Match the released metric conventions, including miRNA's logit threshold."""
    if kind in {"grna", "affinity"}:
        return {"spearman": float(spearmanr(truth.ravel(), logits.ravel()).statistic)}
    if kind == "mirna":
        predicted = (logits > 0.5).astype(int)
        return {
            "subset_accuracy": float(np.mean(np.all(predicted == truth, axis=1))),
            "hamming_loss": float(hamming_loss(truth, predicted)),
        }
    predicted = logits.argmax(axis=1) if kind in CLASSIFICATION_KINDS else logits.astype(int)
    scores = {
        "precision": float(precision_score(truth, predicted, average="macro", zero_division=0)),
        "recall": float(recall_score(truth, predicted, average="macro", zero_division=0)),
        "f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
    }
    if kind in CLASSIFICATION_KINDS:
        scores["accuracy"] = float(accuracy_score(truth, predicted))
    return scores


def prediction_name(split: str, subset: str | None) -> str:
    """File stem of one saved evaluation group: ``<split>`` or ``<split>-<subset>`` (spaces as ``_``)."""
    return split + ("-" + subset.replace(" ", "_") if subset else "")


def recompute_metrics(
    directory: Path, rows: list[dict[str, Any]], task_index: int, *, splits: Collection[str]
) -> dict[tuple[str, str, str], float]:
    """Metrics recomputed from the ``<split>[-<subset>].npz`` predictions a run saved.

    Every saved group must hold exactly the released rows and targets, and finite predictions of the
    task's output width.

    Returns:
        ``(split, subset or "", metric)`` to value, for the evaluation groups in ``splits``.
    """
    _, kind, width = TASKS[task_index]
    values: dict[tuple[str, str, str], float] = {}
    for split, subset, indices in evaluation_groups(rows, kind):
        if split not in splits:
            continue
        name = prediction_name(split, subset)
        with np.load(directory / f"{name}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["indices"], indices)
            truth = targets(rows, indices, kind)
            np.testing.assert_array_equal(saved["target"], truth)
            prediction = saved["prediction"]
            if prediction.shape != (len(indices), width) or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid predictions: {directory}/{name}")
            for metric, value in prediction_metrics(kind, truth, prediction).items():
                values[split, subset or "", metric] = value
    return values
