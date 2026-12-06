"""Parity against the pinned upstream RNA-Type metric functions."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from riboloop_bench.rnatype.data import RfamHit, top_rfam_mask
from riboloop_bench.rnatype.metrics import loo_cosine_knn

PROJECT = "ribospan_benchmarks/benchmark_projects/RNA_Type_Representation_Benchmark"


def _upstream_analyze(ribospan_root: Path):
    project = ribospan_root / PROJECT
    for name in [key for key in sys.modules if key == "scripts" or key.startswith("scripts.")]:
        del sys.modules[name]
    sys.path.insert(0, str(project))
    try:
        return importlib.import_module("scripts.analyze")
    finally:
        sys.path.remove(str(project))


def _upstream_rfam(ribospan_root: Path):
    project = ribospan_root / PROJECT
    if "scripts.analyze" not in sys.modules:
        _upstream_analyze(ribospan_root)
    sys.path.insert(0, str(project))
    try:
        return importlib.import_module("scripts.plotting.rfam")
    finally:
        sys.path.remove(str(project))


@pytest.mark.upstream
def test_knn_accuracy_and_purity_match_upstream(ribospan_root: Path) -> None:
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(48, 12)).astype(np.float32)
    labels = np.asarray([f"class-{index % 4}" for index in range(48)], dtype=object)
    ours = loo_cosine_knn(embeddings, labels.tolist(), k=10)
    upstream = _upstream_analyze(ribospan_root).evaluate_supervised(embeddings, labels, knn_k=10)
    assert ours.accuracy == upstream["knn"]["accuracy"]
    assert ours.purity_mean == upstream["knn"]["purity_mean"]
    assert ours.purity_macro == upstream["knn"]["purity_macro"]
    assert ours.confusion_matrix == upstream["knn"]["confusion_matrix"]


@pytest.mark.upstream
def test_rfam_top20_selection_matches_upstream(ribospan_root: Path) -> None:
    labels = ["RF00010", "RF00002", "RF00010", "RF00001", "RF00002", "RF00003"]
    mapping = [RfamHit(str(index), label, 1.0, 0.0, label) for index, label in enumerate(labels)]
    ours_mask, ours_order = top_rfam_mask(mapping, top_k=3)
    upstream_labels, upstream_mask, upstream_order = _upstream_rfam(ribospan_root)._display_labels(labels, top_k=3)
    assert ours_mask == upstream_mask.tolist()
    assert ours_order == upstream_order
    assert upstream_labels == [label for label, keep in zip(labels, ours_mask, strict=True) if keep]
