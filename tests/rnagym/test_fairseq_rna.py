"""ERNIE-RNA's structural prior must not expose the masked base."""

import torch

from riboloop_bench.models.fairseq_rna import ernie_pair_bias


def test_ernie_prior_matches_canonical_and_wobble_pairs() -> None:
    tokens = torch.tensor([[0, 5, 6, 4, 7, 2]])
    bias = ernie_pair_bias(tokens)[0, :, :, 0]
    assert bias[1, 2] == 2
    assert bias[3, 4] == 3
    torch.testing.assert_close(bias[2, 3], torch.tensor(0.8))
    torch.testing.assert_close(bias, bias.T)
    assert bias[0].count_nonzero() == 0


def test_masked_base_does_not_leak_into_structural_prior() -> None:
    tokens = torch.tensor([[0, 5, 6, 4, 7, 2]])
    tokens[0, 2] = 28  # the mask is outside nucleotide IDs 4..7
    bias = ernie_pair_bias(tokens)[0, :, :, 0]
    assert bias[2].count_nonzero() == 0
    assert bias[:, 2].count_nonzero() == 0
    assert bias[3, 4] == 3
