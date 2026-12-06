"""Strict base-pair F1 and the shared checks of the folding verifiers."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from riboloop_bench.analysis.folding_verify import (
    VerificationError,
    check_embedding_file,
    compare_leaderboard,
    compare_scores,
    folding_units,
    pair_set,
    pairs_in_bounds,
    strict_scores,
    strict_scores_from_sets,
    unit_dataset,
    unit_split,
)


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ([[1, 10], [2, 9]], [[1, 10], [2, 9]], (1.0, 1.0, 1.0)),
        ([[1, 10], [2, 9]], [[1, 10], [3, 8]], (0.5, 0.5, 0.5)),
        ([[1, 10], [2, 9], [3, 8], [4, 7]], [[1, 10]], (0.25, 1.0, 0.4)),
        ([], [], (1.0, 1.0, 1.0)),  # both empty is a perfect prediction
        ([], [[1, 5]], (0.0, 0.0, 0.0)),
        ([[1, 5]], [], (0.0, 0.0, 0.0)),
    ],
)
def test_strict_scores(gold: list[list[int]], pred: list[list[int]], expected: tuple[float, float, float]) -> None:
    assert strict_scores(gold, pred) == pytest.approx(expected)


def test_strict_scores_are_strict_about_endpoints() -> None:
    # a pair shifted by one position is a miss, not a partial hit (no flexible matching)
    assert strict_scores([[1, 10]], [[2, 10]]) == (0.0, 0.0, 0.0)


def test_duplicate_pairs_raise_an_assertion_error() -> None:
    with pytest.raises(VerificationError):
        strict_scores([[1, 10], [1, 10]], [[1, 10]])
    assert issubclass(VerificationError, AssertionError)


def test_set_and_list_scorers_agree() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        pool = [(i, j) for i in range(1, 15) for j in range(i + 4, 20)]
        gold = {pool[k] for k in rng.choice(len(pool), size=rng.integers(0, 6), replace=False)}
        pred = {pool[k] for k in rng.choice(len(pool), size=rng.integers(0, 6), replace=False)}
        assert strict_scores_from_sets(gold, pred) == pytest.approx(strict_scores(sorted(gold), sorted(pred)))


def test_pair_validation() -> None:
    row = {"id": "x", "sequence": "ACGUACGU", "base_pairs": json.dumps([[1, 8], [2, 7]])}
    assert pair_set(row) == {(1, 8), (2, 7)}
    for bad in ([[8, 1]], [[1, 9]], [[0, 3]], [[1.0, 8]], [[True, 8]], [[1, 8], [1, 8]], [[1, 2, 3]]):
        with pytest.raises(VerificationError):
            pair_set({**row, "base_pairs": json.dumps(bad)})
    assert pairs_in_bounds([[8, 1], [2, 7]], 8)
    assert not pairs_in_bounds([[1, 1]], 8)
    assert not pairs_in_bounds([[1, 9]], 8)


def test_units() -> None:
    units = folding_units()
    assert len(units) == 16
    assert units[:5] == [("archiveii-kfold", str(i)) for i in range(5)]
    assert [unit_dataset(u) for u, _ in units[-2:]] == ["bpRNA", "PDB-RNA"]


def test_unit_split() -> None:
    archive = pd.DataFrame(
        {
            "id": ["a", "b", "c", "a", "b", "c"],
            "fold": [0, 0, 0, 1, 1, 1],
            "partition": ["train", "valid", "test", "test", "train", "train"],
        }  # fmt: skip
    ).set_index("id")
    train, tests = unit_split("archiveii-kfold", "0", archive)
    assert train == {"a", "b"} and tests == [("test", "ArchiveII-kfold", {"c"})]
    bprna = pd.DataFrame({"id": list("abcde"), "partition": ["TR0", "VL0", "TS0", "new", "new"]}).set_index("id")
    train, tests = unit_split("bprna", None, bprna)
    assert train == {"a", "b"}
    assert tests == [("ts0", "bpRNA", {"c"}), ("new", "bpRNA-new", {"d", "e"})]
    pdb = pd.DataFrame({"id": list("ab"), "partition": ["train", "test"]}).set_index("id")
    assert unit_split("pdb-rna", None, pdb) == ({"a"}, [("test", "PDB-RNA", {"b"})])


def _scores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["r1", "r2", "r3"],
            "model": ["M"] * 3,
            "track": ["bpRNA", "bpRNA", "PDB-RNA"],
            "recall": [1.0, 0.5, 0.0],
            "precision": [1.0, 0.25, 0.0],
            "F1": [1.0, 1 / 3, 0.0],
        }
    )


def test_compare_scores_and_leaderboard() -> None:
    expected = _scores()
    saved = expected.sample(frac=1, random_state=0).reset_index(drop=True)
    assert compare_scores(expected, saved, ["model", "track", "id"]) == 0.0
    board = pd.DataFrame(
        {
            "track": ["bpRNA", "PDB-RNA", "bpRNA"],
            "model": ["M", "M", "paper-model"],
            "n": [2, 1, 1305],
            "median_F1": [(1 + 1 / 3) / 2, 0.0, 0.9],
            "mean_F1": [(1 + 1 / 3) / 2, 0.0, 0.9],
            "source": ["this run", "this run", "paper"],
        }
    )
    assert compare_leaderboard(expected, board, ["model", "track"]) == pytest.approx(0.0, abs=1e-15)
    tampered = saved.copy()
    tampered.loc[0, "F1"] += 1e-9
    with pytest.raises(AssertionError):
        compare_scores(expected, tampered, ["model", "track", "id"])
    with pytest.raises(VerificationError):
        compare_scores(expected, saved.iloc[:2], ["model", "track", "id"])


def test_embedding_gate(tmp_path: Path) -> None:
    path = tmp_path / "m_X.h5"
    with h5py.File(path, "w") as handle:
        handle["a"] = np.zeros((3, 4), dtype=np.float32)
        handle["b"] = np.zeros((2, 4), dtype=np.float32)
    check_embedding_file(path, {"a": "ACG", "b": "AC"}, 4)
    with pytest.raises(VerificationError):
        check_embedding_file(path, {"a": "ACG", "b": "ACG"}, 4)
    with pytest.raises(VerificationError):
        check_embedding_file(path, {"a": "ACG"}, 4)
