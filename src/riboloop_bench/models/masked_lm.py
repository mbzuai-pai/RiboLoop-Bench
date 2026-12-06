"""Masked-marginal adapter for bidirectional nucleotide language models.

One adapter covers any Hugging Face masked LM — RiboLoop, the multimolecule ports of RNA-FM,
RiNALMo and RNAErnie, and the base class of the vendored RIBOSPAN and AIDO.RNA adapters — because
the protocol only needs three things from such a model: where a nucleotide lands in the token
sequence, which id means "masked", and the vocabulary logits of one forward pass.

Two invariants are checked at construction rather than trusted, since a silent violation
would produce plausible but wrong numbers:

- the tokenizer must map one nucleotide to exactly one token, and its boundary tokens must
  occupy a fixed prefix, so a window position maps to a token position by a constant
  offset;
- the four nucleotides must all resolve to distinct, non-unknown ids, so a log-ratio is
  never taken against an unknown token.

A DNA-alphabet model needs ``U`` folded to ``T`` in *both* directions: in the sequence it
is given and in the token id a log-ratio is read from. Folding only the sequence is a real
bug in a published baseline — the original RiNALMo alphabet has no ``U`` token at all, so
an unfolded lookup silently returns the unknown-token id and every uracil substitution is
scored against ``<unk>``. Nothing raises; the numbers just come out wrong.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from riboloop_bench.models.base import AdapterError, ModelAdapter, dtype_kwargs, resolve_device, resolve_snapshot
from riboloop_bench.models.spec import ModelSpec

if TYPE_CHECKING:
    from riboloop_bench.rnagym.scoring import VariantJob

NUCLEOTIDES = ("A", "U", "C", "G")
PROBE = "ACGUACGUAC"


def fold_alphabet(text: str, alphabet: str) -> str:
    """Fold a sequence or a single base into the model's own alphabet."""
    if alphabet == "dna":
        return text.replace("U", "T")
    return text.replace("T", "U")


def add_boundary_tokens(tokenizer: Any) -> None:
    """Make a fast tokenizer wrap every sequence as ``<cls> … <sep>``, the input its model was trained on."""
    from tokenizers import processors

    cls, sep = tokenizer.cls_token, tokenizer.sep_token
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{cls} $A {sep}", special_tokens=[(cls, tokenizer.cls_token_id), (sep, tokenizer.sep_token_id)]
    )


def _register_provider_classes(spec: ModelSpec) -> None:
    """Import a provider package that registers its own model and tokenizer classes.

    Some Hugging Face namespaces ship custom classes and register them with the auto classes
    at import time. Without that import the auto classes cannot resolve the checkpoint's
    declared tokenizer, and the failure surfaces as an unrelated-looking complaint about not
    being able to build a backend tokenizer — which is what makes this worth doing explicitly
    rather than leaving to chance.

    The package name is taken from the source's namespace, so this stays a rule rather than a
    per-model special case, and a namespace that is not an installed module is simply skipped.
    """
    namespace = spec.source.split("/")[0] if "/" in spec.source else ""
    if not namespace or not namespace.replace("_", "").isalnum():
        return
    try:
        importlib.import_module(namespace)
    except ImportError:
        return


class MaskedLanguageModelAdapter(ModelAdapter):
    """Score jointly masked sites with a bidirectional masked language model."""

    backbone_attribute: str | None = None
    """Encoder submodule for :meth:`nucleotide_states`; ``None`` uses Hugging Face's ``base_model``."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        model: Any,
        tokenizer: Any,
        device: Any,
        forward_kwargs: dict[str, Any] | None = None,
        extra_bases: Sequence[str] = ("-", "N"),
    ) -> None:
        super().__init__(spec)
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.forward_kwargs = dict(forward_kwargs or {})
        self._prefix_length = self._resolve_prefix_length()
        self._special_count = self._count_special_tokens()
        self._mask_id = self._resolve_mask_id()
        self._base_ids = self._resolve_base_ids(extra_bases)

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> MaskedLanguageModelAdapter:
        """Load a masked LM from its snapshot or public source.

        Raises:
            AdapterError: When transformers is unavailable or the weights cannot be loaded.
        """
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as error:
            raise AdapterError(f"{spec.alias}: transformers and torch are required") from error

        _register_provider_classes(spec)
        location = resolve_snapshot(spec)
        options: dict[str, Any] = {"trust_remote_code": True}
        if spec.revision:
            options["revision"] = spec.revision
        try:
            tokenizer = AutoTokenizer.from_pretrained(location, **options)  # type: ignore[no-untyped-call]
            model = AutoModelForMaskedLM.from_pretrained(location, **dtype_kwargs(spec.dtype), **options)
        except Exception as error:  # noqa: BLE001 - loader failures are reported by alias
            raise AdapterError(
                f"{spec.alias}: cannot load masked LM ({type(error).__name__}: {str(error)[:300]})"
            ) from error
        if spec.add_boundary_tokens:
            add_boundary_tokens(tokenizer)

        resolved = resolve_device(device)
        model = model.to(resolved)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        forward_kwargs: dict[str, Any] = {}
        if spec.inference_k is not None:
            forward_kwargs["k"] = spec.inference_k
        adapter = cls(spec, model=model, tokenizer=tokenizer, device=resolved, forward_kwargs=forward_kwargs)
        del torch
        return adapter

    def _resolve_prefix_length(self) -> int:
        """Find how many tokens precede the first nucleotide, and verify one-token bases.

        The offset is located by finding the bare encoding as a contiguous run inside the
        encoding with special tokens, rather than by counting how many special tokens were
        added. Those two numbers differ whenever a tokenizer appends as well as prepends —
        a ``<cls> … <eos>`` tokenizer adds two specials but shifts nucleotides by one — and
        using the count would offset every masked position by the number of trailing
        tokens.
        """
        probe = fold_alphabet(PROBE, self.spec.alphabet)
        encoded = list(self.tokenizer(probe, add_special_tokens=True)["input_ids"])
        bare = list(self.tokenizer(probe, add_special_tokens=False)["input_ids"])
        if len(bare) != len(probe):
            raise AdapterError(
                f"{self.spec.alias}: tokenizer is not single-nucleotide aligned "
                f"({len(bare)} tokens for {len(probe)} nucleotides)"
            )
        if len(encoded) < len(bare):
            raise AdapterError(f"{self.spec.alias}: tokenizer produced fewer special-token encodings than bare tokens")

        offsets = [
            offset for offset in range(len(encoded) - len(bare) + 1) if encoded[offset : offset + len(bare)] == bare
        ]
        if not offsets:
            raise AdapterError(f"{self.spec.alias}: the encoded sequence does not contain the bare token run")
        if len(offsets) > 1:
            raise AdapterError(
                f"{self.spec.alias}: nucleotide alignment is ambiguous; the bare token run appears at offsets {offsets}"
            )
        return offsets[0]

    def _count_special_tokens(self) -> int:
        probe = fold_alphabet(PROBE, self.spec.alphabet)
        return len(self.tokenizer(probe, add_special_tokens=True)["input_ids"]) - len(probe)

    def _tokenize_for_states(self, sequences: list[str]) -> Any:
        return self.tokenizer(sequences, padding=True, truncation=False, return_tensors="pt")

    def nucleotide_states(self, sequences: Sequence[str], *, precision: str = "bfloat16") -> list[Any]:
        """Final encoder state of every nucleotide, boundary and padding tokens removed (CPU float32).

        The encoder is ``backbone_attribute`` or the model's Hugging Face ``base_model``; a model
        without a separate base module is read through ``output_hidden_states``.
        """
        import torch

        if getattr(self.tokenizer, "padding_side", "right") != "right":
            raise AdapterError(f"{self.spec.alias}: nucleotide states need a right-padding tokenizer")
        folded = [fold_alphabet(sequence, self.spec.alphabet) for sequence in sequences]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bfloat16"):
            tokens = self._tokenize_for_states(folded)
            if tokens["attention_mask"].sum(dim=1).tolist() != [len(seq) + self._special_count for seq in folded]:
                raise AdapterError(f"{self.spec.alias}: tokenizer changed nucleotide alignment")
            kwargs = dict(self.forward_kwargs)
            kwargs["attention_mask"] = tokens["attention_mask"].to(self.device)
            input_ids = tokens["input_ids"].to(self.device)
            backbone = (
                getattr(self.model, self.backbone_attribute) if self.backbone_attribute else self.model.base_model
            )
            if backbone is self.model:
                hidden = self.model(input_ids, output_hidden_states=True, **kwargs).hidden_states[-1]
            else:
                hidden = backbone(input_ids, **kwargs).last_hidden_state
        start = self._prefix_length
        return [hidden[i, start : start + len(seq)].float().cpu() for i, seq in enumerate(folded)]

    def _resolve_mask_id(self) -> int:
        mask_id = getattr(self.tokenizer, "mask_token_id", None)
        if mask_id is None:
            raise AdapterError(f"{self.spec.alias}: tokenizer has no mask token, so masked marginals are unavailable")
        return int(mask_id)

    def _resolve_base_ids(self, extra_bases: Sequence[str]) -> dict[str, int]:
        unknown = getattr(self.tokenizer, "unk_token_id", None)
        ids: dict[str, int] = {}
        for base in (*NUCLEOTIDES, *extra_bases):
            folded = fold_alphabet(base, self.spec.alphabet)
            token_id = self.tokenizer.convert_tokens_to_ids(folded)
            if token_id is None or (unknown is not None and token_id == unknown and base in NUCLEOTIDES):
                raise AdapterError(
                    f"{self.spec.alias}: nucleotide {base!r} (folded to {folded!r}) does not resolve to a known token"
                )
            if token_id is not None:
                ids[base] = int(token_id)
        distinct = {ids[base] for base in NUCLEOTIDES}
        if len(distinct) != len(NUCLEOTIDES):
            raise AdapterError(f"{self.spec.alias}: the four nucleotides do not map to distinct token ids")
        return ids

    def _base_id(self, base: str) -> int:
        """Resolve one base to a vocabulary id, accepting either alphabet's spelling."""
        for candidate in (base, fold_alphabet(base, self.spec.alphabet), fold_alphabet(base, "rna")):
            if candidate in self._base_ids:
                return self._base_ids[candidate]
        raise AdapterError(f"{self.spec.alias}: base {base!r} is outside the model vocabulary")

    def score_masked_batch(self, jobs: Sequence[VariantJob]) -> list[float]:
        """Score one batch of variants, masking each variant's sites jointly.

        Returns:
            One summed log-ratio per job, in job order. A job whose sites fall outside the
            encoded window yields NaN rather than a wrong number.
        """
        if not jobs:
            return []
        import torch

        encoded = self.tokenizer(
            [fold_alphabet(job.window, self.spec.alphabet) for job in jobs],
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        token_positions: list[list[int]] = []
        for row, job in enumerate(jobs):
            positions = [self._prefix_length + site.window_position for site in job.sites]
            if any(position >= int(input_ids.shape[1]) for position in positions):
                token_positions.append([])
                continue
            token_positions.append(positions)
            for position in positions:
                input_ids[row, position] = self._mask_id

        forward: dict[str, Any] = dict(self.forward_kwargs)
        if attention_mask is not None:
            forward["attention_mask"] = attention_mask
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, **forward)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        scores: list[float] = []
        for row, job in enumerate(jobs):
            positions = token_positions[row]
            if not positions:
                scores.append(float("nan"))
                continue
            total = 0.0
            for position, site in zip(positions, job.sites, strict=True):
                mutant_id = self._base_id(site.mutant)
                wild_id = self._base_id(site.wild_type)
                total += float(log_probs[row, position, mutant_id] - log_probs[row, position, wild_id])
            scores.append(total)
        return scores

    def masked_site_log_probs_batch(
        self, contexts: Sequence[str], offsets: Sequence[int], bases: Sequence[str]
    ) -> list[dict[str, float]]:
        """Mask exactly one position per context and read its per-base log probabilities.

        Each context is the variant's own sequence, so the remaining mutations of a
        multi-mutant stay in the conditioning context. Exactly one position is masked, which
        is what makes two variants differing only at that position share a forward pass.
        """
        if not contexts:
            return []
        if len(contexts) != len(offsets):
            raise AdapterError(f"{self.spec.alias}: {len(contexts)} contexts against {len(offsets)} offsets")
        import torch

        encoded = self.tokenizer(
            [fold_alphabet(context, self.spec.alphabet) for context in contexts],
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        width = int(input_ids.shape[1])

        positions: list[int] = []
        for row, offset in enumerate(offsets):
            position = self._prefix_length + offset
            if offset < 0 or position >= width:
                positions.append(-1)
                continue
            positions.append(position)
            input_ids[row, position] = self._mask_id

        forward: dict[str, Any] = dict(self.forward_kwargs)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            forward["attention_mask"] = attention_mask.to(self.device)
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, **forward)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        resolved = {base: self._base_ids[base] for base in bases if base in self._base_ids}
        tables: list[dict[str, float]] = []
        for row, position in enumerate(positions):
            if position < 0:
                tables.append({})
                continue
            slab = log_probs[row, position]
            tables.append({base: float(slab[column]) for base, column in resolved.items()})
        return tables

    def window_log_probs_batch(self, windows: Sequence[str], bases: Sequence[str]) -> list[dict[str, list[float]]]:
        """Return one per-base log-probability table per window.

        This is the wild-type-marginal pass: the windows are submitted unmasked, and each
        resulting table serves every variant whose window it is. Padding is excluded by the
        attention mask and each table is sliced to its own window length, so a batch of
        unequal windows is safe.
        """
        if not windows:
            return []
        import torch

        encoded = self.tokenizer(
            [fold_alphabet(window, self.spec.alphabet) for window in windows],
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        forward: dict[str, Any] = dict(self.forward_kwargs)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            forward["attention_mask"] = attention_mask.to(self.device)
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, **forward)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        resolved = {base: self._base_ids[base] for base in bases if base in self._base_ids}
        tables: list[dict[str, list[float]]] = []
        for row, window in enumerate(windows):
            start = self._prefix_length
            slab = log_probs[row, start : start + len(window)]
            tables.append({base: slab[:, index].tolist() for base, index in resolved.items()})
        return tables

    def safe_metadata(self) -> dict[str, Any]:
        """Return provenance for this adapter, with no path or host."""
        metadata = self._base_metadata()
        metadata.update(
            {
                "adapter": type(self).__name__,
                "boundary_prefix_tokens": self._prefix_length,
                "mask_token_id": self._mask_id,
                "vocabulary_size": int(getattr(self.tokenizer, "vocab_size", 0)) or None,
                "forward_kwargs": sorted(self.forward_kwargs),
            }
        )
        return metadata

    def close(self) -> None:
        """Drop references and empty the accelerator cache."""
        self.model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover - exercised only without torch
            return
