"""Nucleotide caching must retain position, duplicates, masks and frozen gradients."""

import copy

import h5py
import numpy as np
import pytest
import torch

from riboloop_bench.rnascope import tokens
from riboloop_bench.rnascope.upstream.bridge import load_head


def prepare(tmp_path, monkeypatch):
    calls = []

    def states(adapter, seqs):
        calls.extend(seqs)
        return [torch.tensor([[float(ord(c)) / 100, float(i), 1.0, -1.0] for i, c in enumerate(seq)]) for seq in seqs]

    monkeypatch.setattr(tokens, "nucleotide_states", states)
    sequences = ["ACG", "UU", "ACG"]
    reference = np.stack([x.mean(0).numpy() for x in states(None, sequences)])
    calls.clear()
    path = tmp_path / "cache.h5"
    with h5py.File(path, "w") as f:
        f.attrs.update(model="test", max_length=3, k=0)
        tokens.write_token_cache(None, sequences, f, reference, 8, 32)
        assert len(calls) == 2
        calls.clear()
        tokens.write_token_cache(None, sequences, f, reference, 8, 32)
        assert not calls
    return path, sequences


@pytest.mark.parametrize("preload", [0, 1024])
def test_token_cache_retains_positions_padding_and_duplicate_rows(tmp_path, monkeypatch, preload):
    path, seqs = prepare(tmp_path, monkeypatch)
    adapter = tokens.TokenCacheAdapter(path, seqs, "test", 3, preload_bytes=preload)
    ids, mask = adapter.tokenize_batch(["ACG", "TT", "ACG"], 3)
    x = adapter(ids, mask)
    assert x.shape == (3, 3, 4)
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0], [1, 1, 1]]
    torch.testing.assert_close(x[0], x[2])
    assert x[0, :, 1].tolist() == [0, 1, 2]
    assert x[1, 2].tolist() == [0, 0, 0, 0]
    assert not list(adapter.parameters()) and not adapter.state_dict()
    adapter.close()
    with h5py.File(path, "r+") as f:
        f["ready"][0] = False
    with pytest.raises(ValueError, match="incomplete"):
        tokens.TokenCacheAdapter(path, seqs, "test", 3)


@pytest.mark.upstream
@pytest.mark.parametrize("name", ["CNN", "ResNet"])
def test_released_heads_match_original_nucleotide_input_and_gradients(tmp_path, monkeypatch, rnascope_upstream, name):
    path, seqs = prepare(tmp_path, monkeypatch)
    adapter = tokens.TokenCacheAdapter(path, seqs, "test", 3)
    ids, mask = adapter.tokenize_batch(["ACG", "UU"], 3)
    cached = adapter(ids, mask)
    direct = torch.tensor(
        [[[0.65, 0, 1, -1], [0.67, 1, 1, -1], [0.71, 2, 1, -1]], [[0.85, 0, 1, -1], [0.85, 1, 1, -1], [0, 0, 0, 0]]]
    )
    torch.manual_seed(42)
    head = load_head(rnascope_upstream, name)(4, level="Sequence", num_labels=2)
    other = copy.deepcopy(head)
    output = head(cached, mask)
    expected = other(direct, mask)
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    expected.square().mean().backward()
    for left, right in zip(head.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad)
    adapter.close()
