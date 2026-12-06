"""Paper baseline immutability and appended-row semantics."""

from __future__ import annotations

import json
from pathlib import Path

from riboloop_bench.rnatype.tables import (
    load_long_context_baselines,
    load_rna_type_baselines,
    write_long_context_tables,
    write_rna_type_table,
)


def _measured(model: str) -> dict:
    return {
        "model": model,
        "inference_k": 12,
        "metrics": {
            space: {"accuracy": 0.5, "purity_mean": 0.4}
            for space in ("overall", "functional", "regulatory", "long", "rfam")
        },
    }


def test_rna_type_baselines_round_trip_and_append(repo_root: Path, tmp_path: Path) -> None:
    source = repo_root / "configs/rnatype/baselines/rna_type_paper.yaml"
    baseline = load_rna_type_baselines(source)
    assert baseline["rows"][0]["accuracy"][0] == 0.865033
    _, _, json_path = write_rna_type_table(source, [_measured("Riboloop-10M-Base")], tmp_path)
    output = json.loads(json_path.read_text())
    assert output["rows"][: len(baseline["rows"])] == [{**row, "source": "paper"} for row in baseline["rows"]]
    assert output["rows"][-1]["model"] == "Riboloop-10M-Base (K=12)"


def test_long_context_native_rows_are_na_in_paper_table(repo_root: Path, tmp_path: Path) -> None:
    source = repo_root / "configs/rnatype/baselines/long_context_paper.yaml"
    baseline = load_long_context_baselines(source)
    assert baseline["rows"][0]["delta_cs"][-1] == 0.313846
    capability = {
        "model": "Riboloop-10M-Base",
        "inference_k": 12,
        "lengths": [
            {
                "length": 512,
                "n_pairs": 10,
                "delta_cs": 0.1,
                "delta_cs_ci_low": 0.0,
                "delta_cs_ci_high": 0.2,
                "c_cross": 0.3,
                "c_cross_ci_low": 0.2,
                "c_cross_ci_high": 0.4,
                "d_distal": 0.01,
                "d_distal_ci_low": 0.0,
                "d_distal_ci_high": 0.02,
            }
        ],
    }
    paper, capability_path = write_long_context_tables(source, [capability], tmp_path)
    assert "Native; context unsupported | N.A. | N.A. | N.A. | N.A. | N.A." in paper.read_text()
    assert "Riboloop-10M-Base (K=12)" in capability_path.read_text()
