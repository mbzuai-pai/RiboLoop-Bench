"""The cache preserves source rows and the released sequence-level pooling/targets."""

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from riboloop_bench.rnascope import pooled
from riboloop_bench.rnascope.tasks import TASKS, target


def test_cache_preserves_rows_deduplicates_and_resumes(tmp_path, monkeypatch) -> None:
    calls = []

    def states(adapter, sequences):
        calls.extend(sequences)
        assert len(set(map(len, sequences))) == 1
        return [torch.tensor([[float(ord(c)), 1.0] for c in s]) for s in sequences]

    monkeypatch.setattr(pooled, "nucleotide_states", states)
    rows = [{"sequence": s, "split": split} for s, split in [("ACGU", "train"), ("A", "test"), ("ACGU", "validation")]]
    with h5py.File(tmp_path / "cache.h5", "w") as f:
        count, _ = pooled.write_features(None, rows, f, 3, 8, 16)
        assert count == 3
        assert sorted(calls) == ["A", "ACG"]
        assert f["sequence"].asstr()[:].tolist() == ["ACG", "A", "ACG"]
        np.testing.assert_allclose(f["pooled"][:], [[(65 + 67 + 71) / 3, 1], [65, 1], [(65 + 67 + 71) / 3, 1]])
        count, _ = pooled.write_features(None, rows, f, 3, 8, 16)
        assert count == 0
        assert len(calls) == 2
        with pytest.raises(ValueError, match="Cached sequences differ"):
            pooled.write_features(None, rows, f, 4, 8, 16)


def test_released_target_encodings() -> None:
    assert target({"label_id": "12"}, "category") == 12
    assert target({"label": "101001"}, "multilabel") == [1, 0, 1, 0, 0, 1]
    assert target({"category": "Nucleus-Exosome"}, "mirna") == [1, 0, 1, 0]
    assert target({"log2_effect": 0.126}, "affinity") == 0.13
    assert target({"score": "1.236"}, "grna") == 1.24


def test_pooling_and_gradients_ignore_padding() -> None:
    class Head(nn.Module):
        def __init__(self, width, level, num_labels):
            super().__init__()
            self.dense = nn.Linear(width, 16)
            self.linear = nn.Linear(16, num_labels)

        def forward(self, features, mask):
            features = (features * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            return self.linear(torch.relu(self.dense(features)))

    states = [torch.randn(4, 5), torch.randn(9, 5)]
    assert pooled.pooling_parity(states, Head, "cpu") < 1e-5


def test_supplement_targets_are_class_indices():
    assert target({"label_int": "1"}, "pas") == 1
    assert target({"type_label": "3"}, "splicing") == 3
    assert target({"type_id": "0"}, "coding") == 0


def _pooled_cache(path, *task_indices) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as f:
        for index in task_indices:
            f.create_dataset(TASKS[index][0].removesuffix(".json") + "/pooled", data=np.zeros((1, 2), "f4"))


def _token_cache(path, task_index) -> None:
    """The layout ``cache-tokens`` writes: one task's states at the file root."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs.update(model="RNA-FM", max_length=1022, k=0, task=TASKS[task_index][0])
        f.create_dataset("sequence", data=["A"], dtype=h5py.string_dtype())
        f.create_dataset("states", data=np.zeros((1, 2), "f4"))


def test_find_cache_prefers_a_task_file_then_a_model_file_that_holds_the_task(tmp_path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    _pooled_cache(first / "RNA-FM.h5", 0)
    _pooled_cache(second / "RNA-FM" / "task-6.h5", 6)
    _pooled_cache(second / "RNA-FM.h5", 0, 6)
    assert pooled.find_cache([first, second], "RNA-FM", 0) == first / "RNA-FM.h5"
    assert pooled.find_cache([first, second], "RNA-FM", 6) == second / "RNA-FM" / "task-6.h5"
    with pytest.raises(FileNotFoundError, match="task 9"):
        pooled.find_cache([first, second], "RNA-FM", 9)


def test_find_cache_passes_over_a_token_cache_for_the_pooled_one(tmp_path) -> None:
    tokens, vectors = tmp_path / "tokens", tmp_path / "pooled"
    _token_cache(tokens / "RNA-FM" / "task-3.h5", 3)
    with pytest.raises(FileNotFoundError, match="token caches serve only CNN/ResNet") as error:
        pooled.find_cache([tokens], "RNA-FM", 3)
    assert "task-3.h5" in str(error.value)
    _pooled_cache(vectors / "RNA-FM.h5", 3)
    assert pooled.find_cache([tokens, vectors], "RNA-FM", 3) == vectors / "RNA-FM.h5"
