"""One way to plug any RNA foundation model into every benchmark.

- :mod:`~riboloop_bench.models.cards`: ``configs/models.yaml`` describes each model once; ``--model`` options.
- :func:`load_model`: card (or alias) to a frozen adapter.
- :func:`nucleotide_states`: per-nucleotide final hidden states, the embedding interface.
- :data:`FAMILIES`: adapter families. A Hugging Face masked LM with one token per nucleotide
  needs only a card (family ``masked_lm``); anything else needs an adapter class.

Each adapter exposes what the benchmarks need: a nucleotide budget, ``nucleotide_states`` for
embedding benchmarks, and masked site log-ratios or sequence log-likelihoods for zero-shot
fitness (:mod:`riboloop_bench.rnagym.scoring`).

Names are imported on first use, so the card helpers work without PyTorch installed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # real names for type checkers; at run time they load on first use
    from riboloop_bench.models.base import AdapterError as AdapterError
    from riboloop_bench.models.base import ModelAdapter as ModelAdapter
    from riboloop_bench.models.cards import CardError as CardError
    from riboloop_bench.models.cards import ModelCard as ModelCard
    from riboloop_bench.models.cards import add_model_arguments as add_model_arguments
    from riboloop_bench.models.cards import card_for as card_for
    from riboloop_bench.models.cards import card_from_args as card_from_args
    from riboloop_bench.models.cards import get_card as get_card
    from riboloop_bench.models.cards import load_cards as load_cards
    from riboloop_bench.models.embeddings import nucleotide_states as nucleotide_states
    from riboloop_bench.models.loading import load_model as load_model
    from riboloop_bench.models.registry import FAMILIES as FAMILIES
    from riboloop_bench.models.registry import build_adapter as build_adapter
    from riboloop_bench.models.registry import describe_families as describe_families

_EXPORTS = {
    "AdapterError": "base",
    "ModelAdapter": "base",
    "CardError": "cards",
    "ModelCard": "cards",
    "add_model_arguments": "cards",
    "card_for": "cards",
    "card_from_args": "cards",
    "get_card": "cards",
    "load_cards": "cards",
    "nucleotide_states": "embeddings",
    "load_model": "loading",
    "FAMILIES": "registry",
    "build_adapter": "registry",
    "describe_families": "registry",
}

__all__ = [
    "FAMILIES",
    "AdapterError",
    "CardError",
    "ModelAdapter",
    "ModelCard",
    "add_model_arguments",
    "build_adapter",
    "card_for",
    "card_from_args",
    "describe_families",
    "get_card",
    "load_cards",
    "load_model",
    "nucleotide_states",
]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
