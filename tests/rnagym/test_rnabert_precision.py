"""RNABert masks retain attention semantics under mixed precision."""

import torch
from torch.nn.functional import scaled_dot_product_attention

from riboloop_bench.models.vendored import _rnabert_mask_dtype


def test_rnabert_mask_matches_bf16_states_and_blocks_masked_keys() -> None:
    hidden = torch.zeros(1, 3, 4, dtype=torch.bfloat16)
    mask = torch.tensor([[[[0.0, 0.0, -10000.0]]]])
    args, kwargs = _rnabert_mask_dtype(None, (hidden,), {"attention_mask": mask})
    assert args[0] is hidden
    assert kwargs["attention_mask"].dtype == torch.bfloat16
    query = torch.zeros(1, 1, 1, 4, dtype=torch.bfloat16)
    key = torch.zeros(1, 1, 3, 4, dtype=torch.bfloat16)
    value = torch.tensor([1.0, 3.0, 100.0], dtype=torch.bfloat16).reshape(1, 1, 3, 1)
    result = scaled_dot_product_attention(query, key, value, attn_mask=kwargs["attention_mask"])
    torch.testing.assert_close(result.float(), torch.tensor([[[[2.0]]]]))


def test_rnabert_float32_mask_is_unchanged() -> None:
    hidden = torch.zeros(1, 3, 4)
    mask = torch.tensor([[[[0.0, -10000.0, 0.0]]]])
    _, kwargs = _rnabert_mask_dtype(None, (hidden,), {"attention_mask": mask})
    assert kwargs["attention_mask"] is mask
