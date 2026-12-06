"""Pinned pair generation and native-context enforcement."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from riboloop_bench.rnatype.long_context import (
    evaluate_pair,
    generate_upstream_pairs,
    load_pair_manifest,
    load_upstream_metrics,
)


class FakeContextEncoder:
    def encode_batch(self, sequences: Sequence[str]) -> list[torch.Tensor]:
        base_index = {"A": 0, "C": 1, "G": 2, "T": 3}
        outputs = []
        for sequence in sequences:
            hidden = torch.zeros((len(sequence), 8), dtype=torch.float32)
            for position, base in enumerate(sequence):
                hidden[position, base_index[base]] = 1.0
                hidden[position, 4] = position / max(len(sequence) - 1, 1)
                hidden[position, 5] = (position % 17) / 17.0
                hidden[position, 6] = len(sequence) / 1022.0
                hidden[position, 7] = 1.0
            outputs.append(hidden)
        return outputs


@pytest.mark.upstream
def test_upstream_smoke_pair_generation(repo_root: Path, ribospan_root: Path, tmp_path: Path) -> None:
    output = tmp_path / "pairs.jsonl"
    summary = generate_upstream_pairs(
        checkout=ribospan_root,
        config_path=repo_root / "configs/rnatype/long_context_native.yaml",
        profile="smoke",
        output_path=output,
    )
    rows = load_pair_manifest(output)
    assert summary["pair_groups"] == 1
    assert len(rows) == 2
    assert {row["control_type"] for row in rows} == {"structured", "native"}
    structured = next(row for row in rows if row["control_type"] == "structured")
    native = next(row for row in rows if row["control_type"] == "native")
    result = evaluate_pair(
        encoder=FakeContextEncoder(),  # type: ignore[arg-type]
        structured=structured,
        native=native,
        upstream_metrics=load_upstream_metrics(ribospan_root),
    )
    assert 990 <= result["length"] <= 1010
    assert result["length_group"] == 1000
    assert all(torch.isfinite(torch.tensor(result[key])) for key in ("delta_cs", "c_cross", "d_distal"))
