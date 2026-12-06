"""The shared model layer on a tiny offline Hugging Face masked LM, as any new model would use it."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from riboloop_bench.models import (
    FAMILIES,
    AdapterError,
    CardError,
    ModelCard,
    add_model_arguments,
    card_from_args,
    load_cards,
    load_model,
    nucleotide_states,
)

REPO = Path(__file__).resolve().parents[2]


def card(folder: Path) -> ModelCard:
    return ModelCard(alias="tiny", family="masked_lm", source=str(folder), nucleotide_limit=60)


def test_any_hugging_face_masked_lm_gives_aligned_nucleotide_states(tiny_model: Path) -> None:
    adapter = load_model(card(tiny_model), device="cpu")
    sequences = ["ACGU", "GGAUCCA", "TTAG"]
    states = nucleotide_states(adapter, sequences)
    assert [tuple(state.shape) for state in states] == [(4, 16), (7, 16), (4, 16)]
    assert all(state.dtype == torch.float32 for state in states)
    # Padding in a batch does not change a sequence's states; T is folded to U for an RNA model.
    alone = nucleotide_states(adapter, ["UUAG"])[0]
    torch.testing.assert_close(states[2], alone, atol=1e-5, rtol=1e-5)
    # The states are the encoder's final layer at the nucleotide positions.
    tokens = adapter.tokenizer(["ACGU"], return_tensors="pt")
    direct = adapter.model.base_model(**tokens).last_hidden_state[0, 1:5]
    torch.testing.assert_close(states[0], direct, atol=1e-5, rtol=1e-5)


def test_add_boundary_tokens_restores_the_training_input(tiny_model: Path, tmp_path: Path) -> None:
    """A tokenizer released without its [CLS]/[SEP] template (as structRFM's is) gets them back from the card."""
    import json
    import shutil

    bare = tmp_path / "bare"
    shutil.copytree(tiny_model, bare)
    config = json.loads((bare / "tokenizer.json").read_text())
    config["post_processor"] = None
    (bare / "tokenizer.json").write_text(json.dumps(config))
    expected = nucleotide_states(load_model(card(tiny_model), device="cpu"), ["ACGU", "GGAUCCA"])
    unwrapped = load_model(card(bare), device="cpu")
    assert unwrapped.tokenizer("ACGU")["input_ids"] == [5, 6, 7, 8]
    wrapped = load_model(replace(card(bare), add_boundary_tokens=True), device="cpu")
    assert wrapped.tokenizer("ACGU")["input_ids"] == [2, 5, 6, 7, 8, 3]
    for state, reference in zip(nucleotide_states(wrapped, ["ACGU", "GGAUCCA"]), expected, strict=True):
        torch.testing.assert_close(state, reference)


def test_untrained_control_keeps_the_architecture_with_seeded_random_weights(tiny_model: Path) -> None:
    trained = nucleotide_states(load_model(card(tiny_model), device="cpu"), ["ACGUACGU"])[0]
    first = nucleotide_states(load_model(card(tiny_model), device="cpu", untrained=True, seed=1), ["ACGUACGU"])[0]
    again = nucleotide_states(load_model(card(tiny_model), device="cpu", untrained=True, seed=1), ["ACGUACGU"])[0]
    assert first.shape == trained.shape
    assert not torch.allclose(first, trained)
    torch.testing.assert_close(first, again)


def test_model_path_goes_through_an_environment_variable(tiny_model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = ModelCard(alias="tiny local", family="masked_lm", source="org/not-on-the-hub", nucleotide_limit=60)
    monkeypatch.setenv("TINY_LOCAL_MODEL_PATH", "/previous")
    adapter = load_model(hidden, path=tiny_model, device="cpu")
    assert adapter.spec.source == "org/not-on-the-hub"
    assert adapter.spec.path_env == "TINY_LOCAL_MODEL_PATH"
    assert len(nucleotide_states(adapter, ["ACG"])[0]) == 3
    assert os.environ["TINY_LOCAL_MODEL_PATH"] == "/previous"  # the path applied to that load only


def test_cli_options_resolve_a_card_and_override_loops(tmp_path: Path) -> None:
    cards = tmp_path / "models.yaml"
    cards.write_text(
        "models:\n  - {alias: mine, family: masked_lm, source: org/mine, nucleotide_limit: 512, inference_k: 4}\n"
    )
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args(["--model", "mine", "--models-file", str(cards), "--k", "2"])
    assert card_from_args(args).inference_k == 2
    with pytest.raises(CardError, match="unknown model"):
        card_from_args(parser.parse_args(["--model", "other", "--models-file", str(cards)]))


def test_causal_families_serve_no_embeddings() -> None:
    class Causal:
        spec = ModelCard(alias="lm", family="causal_lm", source="x", nucleotide_limit=1)

    with pytest.raises(AdapterError, match="no nucleotide states"):
        nucleotide_states(Causal(), ["ACGU"])


@pytest.mark.parametrize("state", [torch.zeros(3, 2), torch.full((4, 2), float("nan"))])
def test_nucleotide_states_require_one_finite_state_per_nucleotide(state: torch.Tensor) -> None:
    class Broken:
        spec = ModelCard(alias="broken", family="masked_lm", source="x", nucleotide_limit=8)

        def nucleotide_states(self, sequences: list[str], *, precision: str) -> list[torch.Tensor]:
            return [state]

    with pytest.raises(AdapterError, match="one finite state per nucleotide"):
        nucleotide_states(Broken(), ["ACGU"])


def test_repository_cards_are_valid() -> None:
    cards = load_cards(REPO / "configs" / "models.yaml")
    assert {card.family for card in cards.values()} <= set(FAMILIES)


def test_card_helpers_import_without_torch() -> None:
    """Analysis steps of the embedding benchmarks run on machines without PyTorch."""
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from riboloop_bench.models import add_model_arguments, card_from_args, get_card\n"
        "print(get_card('RNA-FM').family)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "rnafm_native"


def test_lazy_exports_and_all_agree() -> None:
    import riboloop_bench.models as models

    assert sorted(models.__all__) == sorted(models._EXPORTS)


def test_precision_option(tiny_model: Path) -> None:
    adapter = load_model(card(tiny_model), device="cpu")
    exact = nucleotide_states(adapter, ["ACGUACGU"], precision="float32")[0]
    torch.testing.assert_close(exact, nucleotide_states(adapter, ["ACGUACGU"])[0])  # CPU: autocast is off anyway
    with pytest.raises(ValueError, match="precision"):
        nucleotide_states(adapter, ["ACGU"], precision="float16")
