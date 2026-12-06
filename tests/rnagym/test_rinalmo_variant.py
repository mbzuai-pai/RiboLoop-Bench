"""Per-site RiNALMo scoring retains other mutations and maps uracil to thymine."""

from types import SimpleNamespace

import pytest
import torch

from riboloop_bench.models.spec import ModelSpec
from riboloop_bench.models.vendored import RiNALMoAdapter


def test_rinalmo_masks_only_the_requested_site_and_uses_dna_logits() -> None:
    alphabet = {"A": 4, "T": 5, "C": 6, "G": 7}
    vocabulary = SimpleNamespace(
        encode=lambda seq: [0, *[alphabet[base] for base in seq], 2],
        get_idx=lambda base: alphabet[base],
        mask_idx=8,
        pad_idx=1,
    )
    captured = []

    class Model:
        def __call__(self, tokens):
            captured.append(tokens.clone())
            return {"representation": torch.arange(9).float().expand(*tokens.shape, 9)}

        def lm_mask_head(self, hidden):
            assert hidden.dtype == torch.float32
            return hidden

    spec = ModelSpec("RiNALMo", "rinalmo", "masked_marginals_variant", 1022, "test")
    adapter = RiNALMoAdapter(spec, model=Model(), alphabet=vocabulary, device=torch.device("cpu"))
    scores = adapter.masked_site_log_probs_batch(["ACGU", "AUGU"], [1, 2], ["A", "U", "C", "G"])
    assert captured[0].tolist() == [[0, 4, 8, 7, 5, 2], [0, 4, 5, 8, 5, 2]]
    assert scores[0]["U"] - scores[0]["A"] == pytest.approx(1.0)
