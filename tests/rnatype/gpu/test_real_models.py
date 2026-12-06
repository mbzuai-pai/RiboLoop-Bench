"""Strict real-GPU checks for immutable RiboLoop snapshots."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from riboloop_bench.rnatype.config import load_protocol
from riboloop_bench.rnatype.model import load_encoder


@pytest.mark.gpu
@pytest.mark.parametrize("alias", ["Riboloop-10M-Base", "Riboloop-100M-Base"])
def test_real_model_forward_is_rocm_k12(repo_root: Path, alias: str) -> None:
    assert torch.cuda.is_available()
    assert torch.version.hip
    assert torch.cuda.device_count() == 1
    protocol = load_protocol(repo_root / "configs/rnatype/protocol.yaml")
    model = protocol.model(alias)
    encoder = load_encoder(model, device="cuda:0")
    try:
        output = encoder.mean_pool_batch(["ACGUACGUACGU"])
        assert output.shape == (1, model.hidden_size)
        assert model.k == 12
    finally:
        encoder.close()
