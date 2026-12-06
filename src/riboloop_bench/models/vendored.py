"""Adapters for models served from vendored source packages.

Three models in the matrix cannot be reached through the Hugging Face auto classes: their
repositories ship weights without remote code, or their release is a plain checkpoint plus
a research codebase. Their source lives in the pinned ``vendor/RIBOSPAN-FM`` checkout, and
these adapters import from it rather than from a pip installation, so the code that
produced a number is identified by a commit.

RIBOSPAN and AIDO.RNA reuse the generic masked-marginal machinery: their tokenizers are
Hugging Face tokenizers, so only loading differs. RiNALMo carries its own alphabet and needs
its own masking implementation.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from riboloop_bench.common.paths import VENDOR_ENV, vendor_root
from riboloop_bench.models.base import AdapterError, ModelAdapter, dtype_kwargs, resolve_device, resolve_snapshot
from riboloop_bench.models.masked_lm import MaskedLanguageModelAdapter, fold_alphabet
from riboloop_bench.models.spec import ModelSpec

if TYPE_CHECKING:
    from riboloop_bench.rnagym.scoring import VariantJob


def normalize_sequence(sequence: str) -> str:
    """Use the vendored models' DNA alphabet and retain ambiguous nucleotides as N."""
    sequence = sequence.upper().replace("U", "T")
    return "".join(base if base in "ACGTN" else "N" for base in sequence)


def encode_tokens(tokenizer: Any, sequences: list[str]) -> dict[str, Any]:
    """Tokenise one batch with one token per nucleotide plus CLS/SEP (the vendored tokenizers split on spaces).

    Raises:
        ValueError: If the tokenizer merges, drops or splits nucleotides.
    """
    text = [" ".join(normalize_sequence(sequence)) for sequence in sequences]
    tokens = tokenizer(text, padding=True, truncation=False, return_tensors="pt")
    lengths = tokens["attention_mask"].sum(dim=1).tolist()
    if lengths != [len(sequence) + 2 for sequence in sequences]:
        raise ValueError(f"Tokenizer changed nucleotide lengths: {lengths}")
    return dict(tokens)


MODEL_SRC_ENV = "RIBOSPAN_FM_MODEL_SRC"
"""Overrides the vendored source location; defaults to the pinned submodule."""

DEFAULT_MODEL_SRC = Path("RIBOSPAN-FM/ribospan_benchmarks/model_src")
"""Model-source directory relative to the vendor root (see :func:`riboloop_bench.common.paths.vendor_root`)."""


def model_source_root() -> Path:
    """Resolve the vendored model-source directory.

    ``RIBOSPAN_FM_MODEL_SRC`` names the directory directly. Otherwise it is looked up under
    the vendor root, which ``RIBOLOOP_BENCH_VENDOR`` overrides.

    Raises:
        AdapterError: When neither the override nor the pinned submodule is present.
    """
    override = os.environ.get(MODEL_SRC_ENV)
    if override:
        location = Path(override)
        if not location.is_dir():
            raise AdapterError(f"{MODEL_SRC_ENV} does not point at a directory")
        return location
    location = vendor_root() / DEFAULT_MODEL_SRC
    if not location.is_dir():
        raise AdapterError(
            "the pinned RIBOSPAN-FM checkout is missing; run 'git submodule update --init --recursive' "
            f"or set {VENDOR_ENV} or {MODEL_SRC_ENV}"
        )
    return location


def _ensure_importable(*relative: str) -> Path:
    """Put a vendored package directory on the import path and return it."""
    root = model_source_root()
    for part in relative:
        candidate = root / part
        if candidate.is_dir():
            text = str(candidate)
            if text not in sys.path:
                sys.path.insert(1, text)
            return candidate
    raise AdapterError(f"none of {list(relative)} exists under the vendored model source")


class _PackageMaskedAdapter(MaskedLanguageModelAdapter):
    """Shared loader for vendored masked LMs that expose Hugging Face style classes."""

    package: str = ""
    model_class: str = ""
    config_class: str = ""
    tokenizer_class: str = ""

    def _tokenize_for_states(self, sequences: list[str]) -> Any:
        return encode_tokens(self.tokenizer, sequences)

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> _PackageMaskedAdapter:
        """Load the model and its vendored tokenizer from a local snapshot."""
        _ensure_importable(".")
        try:
            module = __import__(cls.package, fromlist=[cls.model_class, cls.config_class, cls.tokenizer_class])
        except ImportError as error:
            raise AdapterError(f"{spec.alias}: cannot import the vendored {cls.package} package") from error

        model_class = getattr(module, cls.model_class)
        tokenizer_class = getattr(module, cls.tokenizer_class)
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            raise AdapterError(f"{spec.alias}: the vendored {cls.package} package has no file location")
        vocab = Path(module_file).with_name("vocab.txt")
        if not vocab.is_file():
            raise AdapterError(f"{spec.alias}: the vendored {cls.package} package ships no vocab.txt")

        snapshot = resolve_snapshot(spec)
        try:
            tokenizer = tokenizer_class(str(vocab))
            options: dict[str, Any] = dict(dtype_kwargs(spec.dtype))
            if cls.config_class:
                config_class = getattr(module, cls.config_class)
                options["config"] = config_class.from_pretrained(snapshot)
            model = model_class.from_pretrained(snapshot, **options)
        except Exception as error:  # noqa: BLE001 - loader failures are reported by alias
            raise AdapterError(
                f"{spec.alias}: cannot load {cls.package} ({type(error).__name__}: {str(error)[:300]})"
            ) from error

        resolved = resolve_device(device)
        model = model.to(resolved)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return cls(spec, model=model, tokenizer=tokenizer, device=resolved)


class RiboSpanAdapter(_PackageMaskedAdapter):
    """RIBOSPAN masked LM.

    Its vocabulary contains both ``T`` and ``U``, but the tokenizer rewrites ``U`` to
    ``T``, so ``U`` is unreachable and every logit must be read at ``T``. The registry
    declares this model's alphabet as DNA, which is what makes the folding happen.
    """

    package = "ribospan"
    backbone_attribute = "ribospan"
    model_class = "RiboSpanForMaskedLM"
    config_class = "RiboSpanConfig"
    tokenizer_class = "RiboSpanTokenizer"


class AidoRnaBertAdapter(_PackageMaskedAdapter):
    """AIDO.RNA masked LM, served through the vendored ``rnabert`` package."""

    package = "rnabert"
    backbone_attribute = "bert"
    model_class = "RNABertForMaskedLM"
    config_class = "RNABertConfig"
    tokenizer_class = "RNABertTokenizer"

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> _PackageMaskedAdapter:
        adapter = super().from_spec(spec, device=device)
        # The vendored model constructs an FP32 additive mask even with BF16 weights.
        adapter.model.bert.encoder.register_forward_pre_hook(_rnabert_mask_dtype, with_kwargs=True)
        return adapter


def _rnabert_mask_dtype(
    _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Match RNABert's additive attention mask to its attention computation dtype."""
    import torch

    mask = kwargs.get("attention_mask")
    if mask is not None:
        dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else args[0].dtype
        kwargs["attention_mask"] = mask.to(dtype=dtype)
    return args, kwargs


class RiNALMoAdapter(ModelAdapter):
    """RiNALMo masked LM with its own 22-token alphabet.

    The alphabet has no ``U`` entry: ``encode`` rewrites ``U`` to ``T`` internally, but a
    bare index lookup of ``U`` silently returns the unknown-token id. Every base is folded
    to ``T`` before its index is taken, which is the correction this adapter exists for.
    """

    def __init__(self, spec: ModelSpec, *, model: Any, alphabet: Any, device: Any) -> None:
        super().__init__(spec)
        self.model = model
        self.alphabet = alphabet
        self.device = device
        self._load_report: dict[str, int] = {}

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> RiNALMoAdapter:
        """Load RiNALMo from a local checkpoint using the vendored source."""
        _ensure_importable("RiNALMo")
        try:
            import torch
            from rinalmo.config import model_config
            from rinalmo.data.alphabet import Alphabet
            from rinalmo.model.model import RiNALMo
        except ImportError as error:
            raise AdapterError(f"{spec.alias}: cannot import the vendored RiNALMo package or torch") from error

        config = model_config("giga")
        # The fused FlashAttention path is unavailable on many accelerators; the eager
        # path is numerically equivalent and always present.
        config.model.transformer.use_flash_attn = False
        model = RiNALMo(config)

        checkpoint = resolve_snapshot(spec)
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            payload = state.get("state_dict", state) if isinstance(state, dict) else state
            converted = _convert_rinalmo_state(payload, list(model.state_dict().keys()))
            missing, unexpected = model.load_state_dict(converted, strict=False)
        except Exception as error:  # noqa: BLE001 - loader failures are reported by alias
            raise AdapterError(
                f"{spec.alias}: cannot load RiNALMo weights ({type(error).__name__}: {str(error)[:300]})"
            ) from error
        _require_complete_load(spec.alias, missing=list(missing), unexpected=list(unexpected))

        resolved = resolve_device(device)
        model = model.to(resolved)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        adapter = cls(spec, model=model, alphabet=Alphabet(**config["alphabet"]), device=resolved)
        adapter._load_report = {"missing_keys": len(missing), "unexpected_keys": len(unexpected)}
        return adapter

    def nucleotide_states(self, sequences: Sequence[str], *, precision: str = "bfloat16") -> list[Any]:
        """Final representation of every nucleotide, boundary and padding tokens removed (CPU float32)."""
        import torch

        folded = [fold_alphabet(sequence, self.spec.alphabet) for sequence in sequences]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bfloat16"):
            tokens = torch.tensor(self.alphabet.batch_tokenize(folded), device=self.device)
            hidden = self.model(tokens)["representation"]
        return [hidden[i, 1 : len(seq) + 1].float().cpu() for i, seq in enumerate(folded)]

    def _index(self, base: str) -> int:
        return int(self.alphabet.get_idx(fold_alphabet(base, "dna")))

    def masked_site_log_probs_batch(
        self, contexts: Sequence[str], offsets: Sequence[int], bases: Sequence[str]
    ) -> list[dict[str, float]]:
        """Mask one nucleotide in each mutant background, with U looked up as T."""
        import torch

        encoded = [self.alphabet.encode(fold_alphabet(sequence, "dna")) for sequence in contexts]
        width = max(map(len, encoded))
        tokens = torch.tensor(
            [list(row) + [self.alphabet.pad_idx] * (width - len(row)) for row in encoded],
            device=self.device,
        )
        rows = torch.arange(len(contexts), device=self.device)
        positions = torch.tensor(offsets, device=self.device) + 1
        tokens[rows, positions] = self.alphabet.mask_idx
        with torch.inference_mode():
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda" and self.spec.dtype == "bfloat16"
            ):
                representation = self.model(tokens)["representation"]
            # RNAGym keeps RiNALMo's MLM head in FP32 after the BF16 encoder pass.
            logits = self.model.lm_mask_head(representation.float())
        columns = [self._index(base) for base in bases]
        values = logits[rows, positions].float().log_softmax(-1)[:, columns].cpu().tolist()
        return [dict(zip(bases, row, strict=True)) for row in values]

    def score_masked_batch(self, jobs: Sequence[VariantJob]) -> list[float]:
        """Score one batch of variants, masking each variant's sites jointly."""
        if not jobs:
            return []
        import torch

        encoded = [self.alphabet.encode(fold_alphabet(job.window, "dna")) for job in jobs]
        width = max(len(row) for row in encoded)
        padded = [list(row) + [self.alphabet.pad_idx] * (width - len(row)) for row in encoded]
        input_ids = torch.tensor(padded, dtype=torch.long, device=self.device)
        for row, job in enumerate(jobs):
            for site in job.sites:
                input_ids[row, site.window_position + 1] = self.alphabet.mask_idx

        with torch.inference_mode():
            log_probs = torch.log_softmax(self.model(input_ids)["logits"].float(), dim=-1)

        scores: list[float] = []
        for row, job in enumerate(jobs):
            total = 0.0
            for site in job.sites:
                position = site.window_position + 1
                total += float(
                    log_probs[row, position, self._index(site.mutant)]
                    - log_probs[row, position, self._index(site.wild_type)]
                )
            scores.append(total)
        return scores

    def window_log_probs_batch(self, windows: Sequence[str], bases: Sequence[str]) -> list[dict[str, list[float]]]:
        """Return one per-base log-probability table per window."""
        if not windows:
            return []
        import torch

        encoded = [self.alphabet.encode(fold_alphabet(window, "dna")) for window in windows]
        width = max(len(row) for row in encoded)
        padded = [list(row) + [self.alphabet.pad_idx] * (width - len(row)) for row in encoded]
        input_ids = torch.tensor(padded, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            log_probs = torch.log_softmax(self.model(input_ids)["logits"].float(), dim=-1)
        resolved = {base: self._index(base) for base in bases}
        tables: list[dict[str, list[float]]] = []
        for row, window in enumerate(windows):
            slab = log_probs[row, 1 : 1 + len(window)]
            tables.append({base: slab[:, index].tolist() for base, index in resolved.items()})
        return tables

    def safe_metadata(self) -> dict[str, Any]:
        """Return provenance for this adapter."""
        metadata = self._base_metadata()
        metadata.update(
            {
                "adapter": type(self).__name__,
                "boundary_prefix_tokens": 1,
                "mask_token_id": int(self.alphabet.mask_idx),
                "uracil_folded_to_thymine": True,
                **self._load_report,
            }
        )
        return metadata

    def close(self) -> None:
        """Drop references and empty the accelerator cache."""
        self.model = None
        _empty_cache()


DETERMINISTIC_BUFFERS = ("rotary_emb.inv_freq",)
"""Tensors the model recomputes, so their absence from a checkpoint is not a defect."""


def _require_complete_load(alias: str, *, missing: list[str], unexpected: list[str]) -> None:
    """Refuse a checkpoint that only partially populated the model.

    ``load_state_dict(strict=False)`` is needed because the released checkpoint and the eager
    model disagree about module nesting and about which tensors are stored at all. The cost
    of that tolerance is that a genuinely absent weight also passes silently, leaving a
    randomly initialized tensor that produces confident nonsense rather than an error.

    Rotary frequency buffers are exempt because they are derived from the configuration, not
    learned; every other missing tensor is refused.
    """
    material = [name for name in missing if not name.endswith(DETERMINISTIC_BUFFERS)]
    attention = [name for name in material if name.endswith(("to_q.weight", "to_k.weight", "to_v.weight"))]
    if attention:
        raise AdapterError(
            f"{alias}: {len(attention)} attention projection tensors did not load; "
            f"the fused-projection conversion failed (for example {attention[0]})"
        )
    if material:
        raise AdapterError(
            f"{alias}: {len(material)} tensors were missing from the checkpoint and remain randomly "
            f"initialized (for example {material[0]}); refusing to score with a partially loaded model"
        )


def _convert_rinalmo_state(payload: dict[str, Any], expected: Sequence[str]) -> dict[str, Any]:
    """Map the released RiNALMo checkpoint onto the eager model's parameter names.

    The release was trained with the FlashAttention module, which differs from the eager one
    in two ways: it fuses the query, key, and value projections into a single ``Wqkv``
    tensor, and it holds the attention one module level higher, so the eager model's
    ``mh_attn.mh_attn.*`` appears as ``mh_attn.*``.

    The rename is driven by the names the model actually expects rather than by a hard-coded
    pattern, so a checkpoint that does not fit is left alone and caught by the completeness
    check instead of being silently mangled.
    """
    wanted = set(expected)
    converted: dict[str, Any] = {}
    for name, tensor in payload.items():
        if name in wanted:
            converted[name] = tensor
            continue

        if name.endswith(("Wqkv.weight", "Wqkv.bias")):
            suffix = name.rsplit(".", 1)[1]
            stem = name[: -len(f"Wqkv.{suffix}")]
            for prefix in (f"{stem}mh_attn.", stem):
                targets = [f"{prefix}to_{part}.{suffix}" for part in ("q", "k", "v")]
                if all(target in wanted for target in targets):
                    for target, chunk in zip(targets, tensor.chunk(3, dim=0), strict=True):
                        converted[target] = chunk
                    break
            else:
                converted[name] = tensor
            continue

        nested = name.replace(".mh_attn.", ".mh_attn.mh_attn.", 1)
        converted[nested if nested in wanted else name] = tensor
    return converted


def _empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover - exercised only without torch
        return
