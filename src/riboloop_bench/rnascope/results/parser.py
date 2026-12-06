"""Parse RNA-Scope's official log-only outputs without changing its trainers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

PAIR = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9_.() /-]*?):\s*" r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def _split_and_metric(label: str) -> tuple[str, str | None, str]:
    clean = label.strip().split(" - ")[-1].strip().replace(" ", "_")
    lower = clean.lower()
    split = "other"
    subset: str | None = None

    prefix_rules = (
        ("intra-family_", "intra-family-test"),
        ("inter-family_", "inter-family-test"),
        ("validation_", "validation"),
        ("eval_", "validation"),
        ("test_", "test"),
    )
    for prefix, phase in prefix_rules:
        if lower.startswith(prefix):
            split = phase
            clean = clean[len(prefix) :]
            lower = lower[len(prefix) :]
            break
    else:
        match = re.match(r"(?P<subset>.+?)_test_(?P<metric>.+)", clean, flags=re.IGNORECASE)
        if match:
            split = "test"
            subset = match.group("subset")
            clean = match.group("metric")
            lower = clean.lower()
        elif lower.startswith("tests_") or lower.startswith("testl_"):
            split = "test"
            subset, clean = clean.split("_", 1)
            lower = clean.lower()
        elif lower.startswith("test"):
            split = "test"
            clean = clean[4:].lstrip("_")
            lower = clean.lower()
        elif lower.startswith("eval"):
            split = "validation"
            clean = clean[4:].lstrip("_")
            lower = clean.lower()
        elif lower in {"epoch", "step", "training_step", "loss"}:
            split = "train"

    parenthesized = re.search(r"\(([^)]+)\)", clean)
    if parenthesized:
        subset = parenthesized.group(1)
        clean = re.sub(r"\s*\([^)]+\)", "", clean)

    normalized = clean.lower().strip("_")
    normalized = normalized.replace("f1_score", "f1")
    normalized = normalized.replace("spearman_corr", "spearman")
    normalized = normalized.replace("shortl5", "short_l5").replace("longl5", "long_l5")
    normalized = normalized.replace("subsetaccuracy", "subset_accuracy")
    normalized = normalized.replace("hamming_lossprecision", "hamming_loss")
    return split, subset, normalized


def parse_upstream_log(lines: str | Iterable[str]) -> list[dict[str, Any]]:
    """Return every logged scalar with its source line and inferred phase."""
    source = lines.splitlines() if isinstance(lines, str) else list(lines)
    records: list[dict[str, Any]] = []
    current_epoch: int | None = None
    for line_number, line in enumerate(source, start=1):
        pairs = list(PAIR.finditer(line))
        if not pairs:
            continue
        line_split: str | None = None
        line_subset: str | None = None
        for match in pairs:
            label = match.group("label").strip().split(",")[-1].strip()
            value = float(match.group("value"))
            split, subset, metric = _split_and_metric(label)
            # Several official classification trainers emit one prefixed metric followed by
            # bare metrics on the same line, for example
            # ``human_Test Accuracy: ..., Precision: ..., Recall: ..., F1: ...``.
            # Those bare values belong to the same official split and subset.
            if split == "other" and line_split is not None:
                split = line_split
                subset = line_subset
            elif split not in {"other", "train"}:
                line_split = split
                line_subset = subset
            if split == "test" and metric == "eval_subset_accuracy":
                # Preserve the meaning of the upstream logging typo
                # ``TestEval_subset_accuracy``.
                metric = "subset_accuracy"
            if metric == "epoch":
                current_epoch = int(value)
            records.append(
                {
                    "line": line_number,
                    "epoch": current_epoch,
                    "split": split,
                    "subset": subset,
                    "metric": metric,
                    "raw_name": label,
                    "value": value,
                }
            )
    return records


def final_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the last official logged value for each split/subset/metric."""
    selected: dict[tuple[str, str | None, str], dict[str, Any]] = {}
    for record in records:
        if record["split"] in {"train", "other"}:
            continue
        key = (str(record["split"]), record.get("subset"), str(record["metric"]))
        selected[key] = record
    return [selected[key] for key in sorted(selected, key=lambda item: tuple(str(value) for value in item))]


def metrics_for_epoch(records: list[dict[str, Any]], epoch: int) -> list[dict[str, Any]]:
    """Select validation and test metrics emitted by one checkpointed epoch."""
    selected: dict[tuple[str, str | None, str], dict[str, Any]] = {}
    for record in records:
        if record.get("epoch") != epoch or record["split"] in {"train", "other"}:
            continue
        key = (str(record["split"]), record.get("subset"), str(record["metric"]))
        selected[key] = record
    return [selected[key] for key in sorted(selected, key=lambda item: tuple(str(value) for value in item))]


def is_test_split(value: object) -> bool:
    """Return whether a parsed split is an official test split.

    Most RNA-Scope trainers emit a generic ``test`` split. Secondary-structure
    prediction instead emits the two official ``intra-family-test`` and
    ``inter-family-test`` splits.
    """
    return isinstance(value, str) and (value == "test" or value.endswith("-test"))


def has_test_metrics(records: Iterable[dict[str, Any]]) -> bool:
    """Return whether records contain at least one official test metric."""
    return any(is_test_split(record.get("split")) for record in records)
