"""Strict per-RNA scoring and the merge into the released paper leaderboards."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from riboloop_bench.folding.summarize import paper_leaderboard, score_predictions, strict_scores
from riboloop_bench.folding.units import prepare_partitions


def test_strict_scores() -> None:
    recall, precision, f1 = strict_scores([[1, 10], [2, 9]], [[1, 10], [3, 8]])
    assert recall == 0.5
    assert precision == 0.5
    assert f1 == 0.5


def test_empty_structure_score() -> None:
    assert strict_scores([], []) == (1.0, 1.0, 1.0)


def test_one_sided_empty_structures_score_zero() -> None:
    assert strict_scores([[1, 5]], []) == (0.0, 0.0, 0.0)
    assert strict_scores([], [[1, 5]]) == (0.0, 0.0, 0.0)


def test_score_predictions_requires_matching_ids(tmp_path: Path) -> None:
    reference = tmp_path / "test.csv"
    prediction = tmp_path / "preds_test.csv"
    reference.write_text('id,sequence,base_pairs\na,GGAACC,"[[1, 6], [2, 5]]"\nb,AAAA,"[]"\n')
    prediction.write_text('id,base_pairs\nb,"[]"\na,"[[1, 6]]"\n')
    scored = score_predictions(reference, prediction, "m", "PDB-RNA").set_index("id")
    assert scored.loc["a", ["recall", "precision", "F1"]].tolist() == pytest.approx([0.5, 1.0, 2 / 3])
    assert scored.loc["b", "F1"] == 1.0
    assert set(scored.track) == {"PDB-RNA"}

    prediction.write_text('id,base_pairs\na,"[]"\n')
    with pytest.raises(ValueError, match="ID mismatch"):
        score_predictions(reference, prediction, "m", "PDB-RNA")


@pytest.mark.upstream
def test_released_partition_sizes(tmp_path: Path, folding_upstream: Path) -> None:
    train, tests = prepare_partitions("bprna", None, tmp_path / "bprna")
    assert len(pd.read_csv(train)) == 12114
    assert [len(pd.read_csv(path)) for path in tests] == [1305, 5401]

    train, tests = prepare_partitions("pdb-rna", None, tmp_path / "pdb")
    assert len(pd.read_csv(train)) == 141
    assert len(pd.read_csv(tests[0])) == 62

    train, tests = prepare_partitions("archiveii-kfold", "0", tmp_path / "archive")
    assert len(pd.read_csv(train)) + len(pd.read_csv(tests[0])) == 3864


@pytest.mark.upstream
def test_unknown_family_and_missing_fold_are_rejected(tmp_path: Path, folding_upstream: Path) -> None:
    with pytest.raises(ValueError, match="Unknown ArchiveII family"):
        prepare_partitions("archiveii-famfold", "mRNA", tmp_path / "a")
    with pytest.raises(ValueError, match="--fold is required"):
        prepare_partitions("archiveii-kfold", None, tmp_path / "b")


@pytest.mark.upstream
def test_released_leaderboard_is_read_exactly(folding_upstream: Path) -> None:
    leaderboard = paper_leaderboard().set_index(["track", "model"])
    assert leaderboard.loc[("ArchiveII-kfold", "RiNALMo"), "n"] == 3864
    assert leaderboard.loc[("ArchiveII-kfold", "RiNALMo"), "median_F1"] == pytest.approx(0.9538461538461538)
    assert leaderboard.loc[("bpRNA", "ERNIE-RNA"), "median_F1"] == pytest.approx(0.6818181818181818)
    assert leaderboard.loc[("bpRNA-new", "RiNALMo"), "median_F1"] == pytest.approx(0.4333333333333333)
    assert leaderboard.loc[("PDB-RNA", "one-hot"), "median_F1"] == pytest.approx(0.3419131896887929)
