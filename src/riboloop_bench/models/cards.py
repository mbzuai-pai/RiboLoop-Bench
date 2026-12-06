"""Model cards: one YAML entry per model, shared by every frozen-representation benchmark.

A card says which adapter family loads the model, where its weights are, and how the
benchmarks feed it (alphabet, context, inference options). ``configs/models.yaml`` holds the
cards of the benchmarked models; pass another file with ``--models-file`` to add your own.
"""

from __future__ import annotations

import argparse
import functools
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from riboloop_bench.common.paths import repository_root
from riboloop_bench.models.spec import ModelSpec

MODELS_FILE_ENV = "RIBOLOOP_BENCH_MODELS"
"""Overrides the default card file."""

DEFAULT_MODELS_FILE = repository_root() / "configs" / "models.yaml"
"""The repository's card file (the package is installed in editable mode from the checkout)."""


class CardError(ValueError):
    """Raised for a malformed card file or an unknown model alias."""


@dataclass(frozen=True)
class ModelCard:
    """How the benchmarks load and feed one model.

    Attributes:
        alias: Name used for outputs, cache files and tables.
        family: Adapter family (see :data:`riboloop_bench.models.FAMILIES`).
        source: Hugging Face repository, or the checkpoint name when weights are a local file.
        nucleotide_limit: Longest input the benchmarks give the model, in nucleotides;
            longer sequences are cropped or windowed, as each benchmark documents.
        alphabet: ``rna``, or ``dna`` for a model trained with ``T`` (``U`` is folded to ``T``).
        revision: Immutable revision of ``source`` on the Hub.
        path_env: Environment variable that may name a local snapshot or checkpoint;
            ``--model-path`` sets it for one run.
        dtype: Load dtype; on CUDA, embeddings are computed under bfloat16 autocast unless ``--precision``
            (``precision=``) asks for float32.
        inference_k: RiboLoop loop count passed as ``k=`` to every forward; ``None`` otherwise.
        add_boundary_tokens: The released tokenizer adds no ``[CLS]``/``[SEP]`` although the model was trained with
            them (structRFM); the loader adds them.
        parameters: Parameter count, for tables.
        notes: Free text.
    """

    alias: str
    family: str
    source: str
    nucleotide_limit: int
    alphabet: str = "rna"
    revision: str | None = None
    path_env: str | None = None
    dtype: str = "float32"
    inference_k: int | None = None
    add_boundary_tokens: bool = False
    parameters: int | None = None
    notes: str = ""

    def spec(self, scoring_mode: str) -> ModelSpec:
        """The adapter spec for this card under one scoring mode."""
        return ModelSpec(
            alias=self.alias,
            family=self.family,
            scoring_mode=scoring_mode,
            nucleotide_limit=self.nucleotide_limit,
            source=self.source,
            revision=self.revision,
            path_env=self.path_env,
            parameters=self.parameters,
            alphabet=self.alphabet,
            dtype=self.dtype,
            inference_k=self.inference_k,
            add_boundary_tokens=self.add_boundary_tokens,
        )


def _card(entry: Mapping[str, Any], where: str) -> ModelCard:
    known = {field.name for field in fields(ModelCard)}
    unknown = set(entry) - known
    if unknown:
        raise CardError(f"{where}: unknown keys {sorted(unknown)}")
    missing = {"alias", "family", "source", "nucleotide_limit"} - set(entry)
    if missing:
        raise CardError(f"{where}: missing keys {sorted(missing)}")
    values = dict(entry)
    if values.get("revision") is not None:
        values["revision"] = str(values["revision"])  # an unquoted YAML date or number
    card = ModelCard(**values)
    if card.alphabet not in ("rna", "dna"):
        raise CardError(f"{where}: alphabet must be rna or dna")
    if not isinstance(card.nucleotide_limit, int) or card.nucleotide_limit < 1:
        raise CardError(f"{where}: nucleotide_limit must be a positive integer")
    return card


def load_cards(path: str | Path | None = None) -> dict[str, ModelCard]:
    """Read a card file; the default is ``$RIBOLOOP_BENCH_MODELS`` or ``configs/models.yaml``."""
    location = Path(path or os.environ.get(MODELS_FILE_ENV) or DEFAULT_MODELS_FILE).resolve()
    if not location.is_file():
        raise CardError(f"no card file at {location}; pass --models-file or set {MODELS_FILE_ENV}")
    return dict(_read_cards(location, location.stat().st_mtime_ns))


@functools.lru_cache(maxsize=8)
def _read_cards(location: Path, modified: int) -> dict[str, ModelCard]:
    """Parse one card file; cached per path and modification time (registries resolve many entries)."""
    del modified
    document = yaml.safe_load(location.read_text())
    if not isinstance(document, Mapping) or not isinstance(document.get("models"), list):
        raise CardError(f"{location}: expected a mapping with a `models` list")
    cards: dict[str, ModelCard] = {}
    for index, entry in enumerate(document["models"]):
        card = _card(entry, f"{location.name}: models[{index}]")
        if card.alias in cards:
            raise CardError(f"{location.name}: duplicate alias {card.alias!r}")
        cards[card.alias] = card
    return cards


OPERATING_POINT = ("nucleotide_limit", "dtype", "inference_k")
"""Card fields a benchmark registry entry may override; the model's identity stays the card's."""


def card_for(entry: Mapping[str, Any], path: str | Path | None = None) -> ModelCard:
    """The card a benchmark registry entry names (``card: <alias>``), with its operating-point overrides.

    Raises:
        CardError: For a missing or unknown card, or an override outside :data:`OPERATING_POINT`.
    """
    if not entry.get("card"):
        raise CardError("a registry entry must name a card (card: <alias>)")
    overrides = {key: entry[key] for key in OPERATING_POINT if key in entry}
    return replace(get_card(str(entry["card"]), path), **overrides)


def get_card(alias: str, path: str | Path | None = None) -> ModelCard:
    """The card for one alias.

    Raises:
        CardError: For an alias the card file does not define.
    """
    cards = load_cards(path)
    if alias not in cards:
        raise CardError(f"unknown model {alias!r}; known models: {', '.join(cards)}")
    return cards[alias]


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """``--model`` (a card alias), ``--model-path``, ``--models-file`` and ``--k``."""
    group = parser.add_argument_group("model")
    group.add_argument("--model", required=True, help="Model card alias, for example 100M-Alpha or RNA-FM")
    group.add_argument("--model-path", type=Path, help="Local snapshot or checkpoint (default: the card's source)")
    group.add_argument("--models-file", type=Path, help="Card file (default: configs/models.yaml)")
    group.add_argument("--k", type=int, help="RiboLoop inference loops, overriding the card")


def card_from_args(args: argparse.Namespace) -> ModelCard:
    """The card named by ``--model``, with ``--k`` applied."""
    card = get_card(args.model, args.models_file)
    return card if args.k is None else replace(card, inference_k=args.k)
