from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from riboloop_bench.rnascope.models.riboloop import RiboLoopAdapter, RiboLoopRuntimeConfig

OPERATING_POINT = {"revision": "immutable", "max_nucleotide_length": 6, "inference_k": 12}


class FakeTokenizer:
    all_special_ids = [0, 1, 2]
    model_max_length = 8
    pad_token_id = 1
    vocabulary = {"A": 4, "C": 5, "G": 6, "U": 7, "N": 8}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 2

    def __call__(self, sequences: list[str], **_: object) -> dict[str, torch.Tensor]:
        rows = [[0, *(self.vocabulary.get(base, 8) for base in sequence), 2] for sequence in sequences]
        width = max(len(row) for row in rows)
        ids = torch.full((len(rows), width), 1, dtype=torch.long)
        attention = torch.zeros_like(ids)
        special = torch.zeros_like(ids)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = torch.tensor(row)
            attention[index, : len(row)] = 1
            special[index, 0] = 1
            special[index, len(row) - 1] = 1
        return {"input_ids": ids, "attention_mask": attention, "special_tokens_mask": special}


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3, max_position_embeddings=8)
        self.weight = nn.Parameter(torch.ones(1))
        self.seen_k: int | None = None

    def forward(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor, k: int) -> SimpleNamespace:
        self.seen_k = k
        hidden = input_ids.to(dtype=torch.float32).unsqueeze(-1).repeat(1, 1, 3)
        hidden = hidden * attention_mask.unsqueeze(-1)
        return SimpleNamespace(last_hidden_state=hidden)


class MergedTokenizer(FakeTokenizer):
    def __call__(self, sequences: list[str], **kwargs: object) -> dict[str, torch.Tensor]:
        result = super().__call__(sequences, **kwargs)
        result["special_tokens_mask"][0, 1] = 1
        return result


def test_adapter_removes_special_tokens_and_aligns_nucleotides() -> None:
    model = FakeModel()
    adapter = RiboLoopAdapter(model, FakeTokenizer(), **OPERATING_POINT)
    input_ids, alignment = adapter.tokenize_batch(["ACG", "UT"], max_length=6)

    embeddings = adapter(input_ids, alignment)

    assert model.seen_k == 12
    assert tuple(embeddings.shape) == (2, 6, 3)
    assert alignment.tolist() == [[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]]
    assert embeddings[0, :, 0].tolist() == [4.0, 5.0, 6.0, 0.0, 0.0, 0.0]
    assert embeddings[1, :, 0].tolist() == [7.0, 7.0, 0.0, 0.0, 0.0, 0.0]
    assert all(not parameter.requires_grad for parameter in adapter.parameters())
    adapter.train()
    assert not adapter.training
    assert not adapter.model.training


def test_adapter_rejects_non_nucleotide_tokenization() -> None:
    adapter = RiboLoopAdapter(
        FakeModel(), MergedTokenizer(), revision="immutable", max_nucleotide_length=6, inference_k=12
    )
    with pytest.raises(ValueError, match="not nucleotide aligned"):
        adapter.tokenize_batch(["ACG"], max_length=6)


def test_adapter_preserves_rnascope_requested_nucleotide_width() -> None:
    adapter = RiboLoopAdapter(
        FakeModel(), FakeTokenizer(), revision="immutable", max_nucleotide_length=6, inference_k=12
    )
    input_ids, alignment = adapter.tokenize_batch(["ACG", "UT"], max_length=6)

    embeddings = adapter(input_ids, alignment)

    assert input_ids.shape[1] == 8
    assert embeddings.shape[1] == 6
    assert alignment.shape[1] == 6


def test_runtime_config_prefers_model_path_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RIBOLOOP_TEST_MODEL_PATH", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    config = RiboLoopRuntimeConfig.from_environment(
        model_path_env="RIBOLOOP_TEST_MODEL_PATH",
        revision="immutable",
        inference_k=12,
        default_model_id="example-org/example-model",
    )
    assert config.model_name_or_path == str(tmp_path)
    assert config.local_files_only


def test_runtime_config_falls_back_to_published_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RIBOLOOP_TEST_MODEL_PATH", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    config = RiboLoopRuntimeConfig.from_environment(
        model_path_env="RIBOLOOP_TEST_MODEL_PATH",
        revision="immutable",
        inference_k=12,
        default_model_id="example-org/example-model",
    )
    assert config.model_name_or_path == "example-org/example-model"
    assert not config.local_files_only
    with pytest.raises(RuntimeError, match="RIBOLOOP_TEST_MODEL_PATH"):
        RiboLoopRuntimeConfig.from_environment(
            model_path_env="RIBOLOOP_TEST_MODEL_PATH", revision="immutable", inference_k=12
        )
