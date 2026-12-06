"""RNA-Type with a model that is not RiboLoop: a protocol entry naming a card."""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.models import ModelCard, load_model
from riboloop_bench.rnatype.config import ModelProtocol, _model_entry
from riboloop_bench.rnatype.model import AdapterEncoder


def test_a_carded_protocol_entry_takes_context_and_loops_from_its_card() -> None:
    entry = _model_entry({"card": "RNAErnie", "hidden_size": 768}, 0)
    assert (entry.alias, entry.card.alias, entry.k, entry.nucleotide_limit) == ("RNAErnie", "RNAErnie", 0, 510)
    riboloop = _model_entry({"alias": "Alpha", "card": "100M-Alpha", "hidden_size": 2048, "nucleotide_limit": 800}, 1)
    assert (riboloop.alias, riboloop.k, riboloop.nucleotide_limit, riboloop.revision) == (
        "Alpha",
        8,
        800,
        "a7371b39f444dce996940801c5fc9c5b0658c8ce",
    )
    assert _model_entry({"card": "100M-Alpha", "hidden_size": 2048, "inference_k": 4}, 2).k == 4


def test_adapter_encoder_pools_any_model(tiny_model: Path) -> None:
    card = ModelCard(alias="tiny", family="masked_lm", source=str(tiny_model), nucleotide_limit=60)
    adapter = load_model(card)
    encoder = AdapterEncoder(adapter, ModelProtocol("tiny", card, 16))
    states = encoder.encode_batch(["ACGU", "GGAN"])
    assert [tuple(state.shape) for state in states] == [(4, 16), (4, 16)]
    assert encoder.mean_pool_batch(["ACGU", "GGAUC"]).shape == (2, 16)
    assert encoder.safe_metadata()["card"] == "tiny"
    with pytest.raises(ValueError, match="native limit"):
        encoder.encode_batch(["A" * 61])
    wrong = AdapterEncoder(adapter, ModelProtocol("tiny", card, 32))
    with pytest.raises(RuntimeError, match="hidden size"):
        wrong.encode_batch(["ACGU"])
