"""Embedding writers: input normalisation, token alignment, validation, resumption and job dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from riboloop_bench.folding import adapter_embeddings, cli
from riboloop_bench.folding.embedding_io import verify_embeddings
from riboloop_bench.models.vendored import encode_tokens, normalize_sequence


def test_rna_input_uses_dna_alphabet_without_dropping_ambiguous_bases() -> None:
    sequence = "acgtunrykmswbdhv"
    assert normalize_sequence(sequence) == "ACGTT" + "N" * 11
    assert len(normalize_sequence(sequence)) == len(sequence)


def test_missing_embedding_cannot_reach_training(tmp_path: Path) -> None:
    data = pd.DataFrame({"id": ["a", "b"], "sequence": ["AC", "UGA"]})
    with h5py.File(tmp_path / "embeddings.h5", "w") as output:
        output.create_dataset("a", data=np.zeros((2, 4), dtype=np.float32))
        verify_embeddings(output, data, 4, complete=False)
        with pytest.raises(ValueError, match="IDs"):
            verify_embeddings(output, data, 4, complete=True)
        output.create_dataset("b", data=np.ones((3, 4), dtype=np.float32))
        verify_embeddings(output, data, 4, complete=True)


@pytest.mark.parametrize(
    "values",
    [
        np.zeros((1, 4), dtype=np.float32),
        np.full((2, 4), np.nan, dtype=np.float32),
        np.zeros((2, 4), dtype=np.float16),
    ],
)
def test_invalid_saved_embedding_is_rejected(tmp_path: Path, values: Any) -> None:
    data = pd.DataFrame({"id": ["a"], "sequence": ["AC"]})
    with h5py.File(tmp_path / "embeddings.h5", "w") as output:
        output.create_dataset("a", data=values)
        with pytest.raises(ValueError):
            verify_embeddings(output, data, 4, complete=True)


class SpaceTokenizer:
    """One token per whitespace-separated symbol, plus CLS/SEP, right-padded."""

    def __init__(self, merge: bool = False) -> None:
        self.merge = merge

    def __call__(self, text: list[str], **kwargs: Any) -> dict[str, Any]:
        lengths = [len(item.split()) + 2 - (1 if self.merge else 0) for item in text]
        width = max(lengths)
        mask = torch.tensor([[1] * n + [0] * (width - n) for n in lengths])
        return {"input_ids": mask.clone(), "attention_mask": mask}


def test_foundation_tokens_keep_one_token_per_nucleotide() -> None:
    tokens = encode_tokens(SpaceTokenizer(), ["ACGU", "GN", "AGDDAC"])
    assert tokens["attention_mask"].sum(dim=1).tolist() == [6, 4, 8]
    with pytest.raises(ValueError, match="changed nucleotide lengths"):
        encode_tokens(SpaceTokenizer(merge=True), ["ACGU"])


class FakeAdapter:
    """Nucleotide ``i`` of a sequence gets the state ``[i, len]``; records batches, precisions and closing."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.precisions: set[str] = set()
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_adapter_writer_resumes_and_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = FakeAdapter()
    loaded: list[Any] = []

    def fake_load(card: Any, path: Any, device: str) -> FakeAdapter:
        loaded.append((card.alias, card.nucleotide_limit, card.inference_k, path, device))
        return adapter

    def fake_states(model: FakeAdapter, sequences: list[str], precision: str) -> list[Any]:
        model.batches.append(sequences)
        model.precisions.add(precision)
        return [torch.tensor([[float(i), float(len(s))] for i in range(len(s))]) for s in sequences]

    monkeypatch.setattr(adapter_embeddings, "load_model", fake_load)
    monkeypatch.setattr(adapter_embeddings, "nucleotide_states", fake_states)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seqs = tmp_path / "data.csv"
    seqs.write_text("id,sequence\nlong,acgtacgt\nshort,GGT\nmid,ACGUA\n")
    output = tmp_path / "out" / "M_PDB-RNA.h5"
    command = ["extract", "--model", "100M-Alpha", "--k", "10", "--input", str(seqs), "--output", str(output)]

    cli.main([*command, "--batch-size", "2", "--limit", "2"])
    assert loaded == [("100M-Alpha", 1022, 10, None, "cuda")]
    assert adapter.batches == [["GGU", "ACGUACGU"]] and adapter.closed
    assert adapter.precisions == {"float32"}  # the reported Folding embeddings were float32
    cli.main([*command, "--precision", "bfloat16"])
    assert adapter.batches[-1] == ["ACGUA"] and adapter.precisions == {"float32", "bfloat16"}
    with h5py.File(output, "r") as saved:
        assert sorted(saved) == ["long", "mid", "short"]
        assert saved["mid"][:, 0].tolist() == [0, 1, 2, 3, 4]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="--no-require-gpu"):
        cli.main(command)
    cli.main([*command, "--no-require-gpu"])
    assert loaded[-1][-1] == "cpu"

    seqs.write_text("id,sequence\nhuge," + "A" * 1023 + "\n")
    with pytest.raises(ValueError, match="exceed the full-length context"):
        cli.main(command)


def test_verify_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    seqs = tmp_path / "data.csv"
    seqs.write_text("id,sequence\na,AC\n")
    embeddings = tmp_path / "M_data.h5"
    with h5py.File(embeddings, "w") as output:
        output.create_dataset("a", data=np.zeros((2, 4), dtype=np.float32))
    cli.main(["verify", "--input", str(seqs), "--embeddings", str(embeddings), "--hidden-size", "4"])
    assert "verified=" in capsys.readouterr().out
    with pytest.raises(ValueError, match="shape"):
        cli.main(["verify", "--input", str(seqs), "--embeddings", str(embeddings), "--hidden-size", "8"])
