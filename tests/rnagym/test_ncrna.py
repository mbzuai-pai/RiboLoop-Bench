"""The updated leaderboard preserves negative correlations and finite coverage."""

import numpy as np
import pandas as pd
import pytest

from riboloop_bench.rnagym import cli, ncrna
from riboloop_bench.rnagym.ncrna import signed_spearman


def test_signed_spearman_keeps_negative_sign_and_paired_coverage() -> None:
    frame = pd.DataFrame({"DMS_score": [1, 2, 3, 4, np.nan, 6], "model_score": [3, 2, 1, np.nan, 9, np.inf]})
    rho, count = signed_spearman(frame)
    assert rho == pytest.approx(-1.0)
    assert count == 3


@pytest.mark.parametrize("scope,expected", [("ncrna", {"short"}), ("all", {"short", "coding", "splicing"})])
def test_scope_preserves_ncrna_and_scores_windowed_coding(tmp_path, monkeypatch, scope, expected) -> None:
    references = pd.DataFrame(
        {
            "DMS_ID": ["short", "coding", "splicing"],
            "RNA_TYPE": ["Ribozyme", "mRNA-coding", "mRNA-splicing"],
            "RAW_CONSTRUCT_SEQ": ["ACGU", "ACGUACGU", "ACGU"],
        }
    )
    reference_path = tmp_path / "reference.csv"
    references.to_csv(reference_path, index=False)
    for name in references.DMS_ID:
        table = pd.DataFrame({"mutant": ["A1G", "C2U", "A1G,C2U"], "DMS_score": [1, 2, 3]})
        if name == "splicing":  # staged tables may also be parquet
            table.to_parquet(tmp_path / f"{name}.parquet", index=False)
        else:
            table.to_csv(tmp_path / f"{name}.csv", index=False)

    class FakeAdapter:
        nucleotide_limit = 4

        def masked_site_log_probs_batch(self, contexts, offsets, bases):
            assert len(contexts) == 1  # Six tokens allow one four-base context plus boundaries.
            assert all(len(context) <= 4 for context in contexts)
            assert all(0 <= pos < len(context) for context, pos in zip(contexts, offsets, strict=True))
            return [{base: float(-i) for i, base in enumerate(bases)} for _ in contexts]

        def close(self):
            pass

    monkeypatch.setattr(ncrna, "load_model", lambda card, **kwargs: FakeAdapter())
    out = tmp_path / "scores"
    assert (
        cli.main(
            [
                "score",
                "--reference-sheet",
                str(reference_path),
                "--assays-dir",
                str(tmp_path),
                "--output-dir",
                str(out),
                "--model-path",
                str(tmp_path),
                "--model",
                "10M-Alpha",
                "--scope",
                scope,
                "--strategy",
                "wt-fill",
                "--nucleotide-limit",
                "4",
                "--max-batch-tokens",
                "6",
            ]
        )
        == 0
    )
    rows = pd.read_csv(out / "assay_results.csv").set_index("assay")
    assert set(rows.index) == expected
    assert sorted(path.name for path in out.iterdir()) == sorted(f"{name}.csv" for name in {*expected, "assay_results"})
    assert (rows.n_scored == 3).all()
    if scope == "all":
        assert rows.loc["coding", "n_windowed"] == 3
        assert rows.loc["splicing", "n_windowed"] == 0
