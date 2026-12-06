"""Load any carded model as a frozen adapter."""

from __future__ import annotations

import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from riboloop_bench.models.base import AdapterError, ModelAdapter, dtype_kwargs, resolve_device, resolve_snapshot
from riboloop_bench.models.cards import ModelCard, get_card
from riboloop_bench.models.registry import FAMILIES, build_adapter
from riboloop_bench.models.spec import MASKED_MARGINALS_VARIANT, ModelSpec


def _scoring_mode(family: str) -> str:
    """A mode the family serves; embeddings do not depend on it."""
    if family not in FAMILIES:
        raise AdapterError(f"unknown adapter family {family!r}; known families: {sorted(FAMILIES)}")
    modes = FAMILIES[family][1]
    return MASKED_MARGINALS_VARIANT if MASKED_MARGINALS_VARIANT in modes else sorted(modes)[0]


def load_model(
    model: str | ModelCard,
    *,
    path: str | Path | None = None,
    models_file: str | Path | None = None,
    scoring_mode: str | None = None,
    device: str | None = None,
    untrained: bool = False,
    seed: int = 42,
) -> ModelAdapter:
    """Load one model, frozen and in evaluation mode.

    Args:
        model: A card, or the alias of a card in ``models_file``.
        path: Local snapshot or checkpoint; it is passed through the card's ``path_env`` so the
            location never enters a spec or a provenance record.
        scoring_mode: Needed only for fitness scoring; embedding users can leave it unset.
        untrained: Keep the architecture and tokenizer but draw seeded random weights (a control
            for "is the signal learned?"); Hugging Face masked LMs only.
    """
    card = model if isinstance(model, ModelCard) else get_card(model, models_file)
    if path is None:
        return _build(card, scoring_mode, device=device, untrained=untrained, seed=seed)
    variable = card.path_env or re.sub(r"\W", "_", card.alias.upper()) + "_MODEL_PATH"
    previous = os.environ.get(variable)
    os.environ[variable] = str(Path(path).expanduser().resolve())
    try:
        return _build(replace(card, path_env=variable), scoring_mode, device=device, untrained=untrained, seed=seed)
    finally:  # the path is for this load only
        if previous is None:
            del os.environ[variable]
        else:
            os.environ[variable] = previous


def _build(
    card: ModelCard, scoring_mode: str | None, *, device: str | None, untrained: bool, seed: int
) -> ModelAdapter:
    spec = card.spec(scoring_mode or _scoring_mode(card.family))
    if untrained:
        return _untrained(spec, device=device, seed=seed)
    return build_adapter(spec, device=device)


def _untrained(spec: ModelSpec, *, device: str | None, seed: int) -> ModelAdapter:
    if spec.family != "masked_lm":
        raise AdapterError(f"{spec.alias}: random weights are available for Hugging Face masked LMs only")
    import torch
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

    from riboloop_bench.models.masked_lm import MaskedLanguageModelAdapter, _register_provider_classes

    _register_provider_classes(spec)
    torch.manual_seed(seed)
    location = resolve_snapshot(spec)
    options: dict[str, Any] = {"trust_remote_code": True}
    if spec.revision:
        options["revision"] = spec.revision
    config = AutoConfig.from_pretrained(location, **options)
    loader: Any = AutoModelForMaskedLM
    model = loader.from_config(config, trust_remote_code=True, **dtype_kwargs(spec.dtype))
    resolved = resolve_device(device)
    model = model.eval().requires_grad_(False).to(resolved)
    tokenizer = AutoTokenizer.from_pretrained(location, **options)  # type: ignore[no-untyped-call]
    forward = {} if spec.inference_k is None else {"k": spec.inference_k}
    return MaskedLanguageModelAdapter(spec, model=model, tokenizer=tokenizer, device=resolved, forward_kwargs=forward)
