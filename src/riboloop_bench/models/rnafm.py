"""Native RNA-FM adapter using the upstream ``fm`` package.

RNAGym's published RNA-FM row is produced by the authors' own ``fm`` package rather than a
Hugging Face port, and the two do not share a tokenizer implementation. Scoring RNA-FM
through this adapter keeps the reproduced baseline row directly comparable with the
published one; the Hugging Face port is available through the generic masked-LM family
when a port, not the original, is what is being measured.

The ESM-1b-style alphabet is fixed: ``<cls>`` occupies position 0, so a window position
maps to a token position by a constant offset of one.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from riboloop_bench.models.base import AdapterError, ModelAdapter, resolve_device, resolve_snapshot
from riboloop_bench.models.masked_lm import fold_alphabet
from riboloop_bench.models.spec import ModelSpec

if TYPE_CHECKING:
    from riboloop_bench.rnagym.scoring import VariantJob

PACKAGE_ENV = "RNAFM_PACKAGE_PATH"
"""Optional directory containing the ``fm`` package, for a source checkout.

An installed ``rna-fm`` distribution needs no path; the variable exists so a specific
source checkout can be pinned instead of whatever is installed.
"""


class RNAFMAdapter(ModelAdapter):
    """Score jointly masked sites with the original RNA-FM release."""

    def __init__(self, spec: ModelSpec, *, model: Any, alphabet: Any, device: Any) -> None:
        super().__init__(spec)
        self.model = model
        self.alphabet = alphabet
        self.device = device
        self.batch_converter = alphabet.get_batch_converter()

    def nucleotide_states(self, sequences: Sequence[str], *, precision: str = "bfloat16") -> list[Any]:
        """Final-layer representation of every nucleotide, ``<cls>``/``<eos>``/padding removed (CPU float32)."""
        import torch

        folded = [fold_alphabet(sequence, self.spec.alphabet) for sequence in sequences]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bfloat16"):
            _, _, tokens = self.batch_converter([(str(i), seq) for i, seq in enumerate(folded)])
            layer = self.model.num_layers
            hidden = self.model(tokens.to(self.device), repr_layers=[layer])["representations"][layer]
        return [hidden[i, 1 : len(seq) + 1].float().cpu() for i, seq in enumerate(folded)]

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> RNAFMAdapter:
        """Load RNA-FM from a local checkpoint using the vendored ``fm`` package.

        Raises:
            AdapterError: When the package directory or checkpoint cannot be resolved.
        """
        import importlib.util
        import os

        package_path = os.environ.get(PACKAGE_ENV)
        if package_path:
            if not Path(package_path).is_dir():
                raise AdapterError(f"{spec.alias}: {PACKAGE_ENV} does not point at a directory")
            if package_path not in sys.path:
                sys.path.insert(1, package_path)
        elif importlib.util.find_spec("fm") is None:
            raise AdapterError(f"{spec.alias}: the 'fm' package is not importable; install rna-fm or set {PACKAGE_ENV}")

        try:
            import functools

            import fm
            import torch
        except ImportError as error:
            raise AdapterError(f"{spec.alias}: cannot import the 'fm' package or torch") from error

        # The released checkpoint stores an argparse Namespace, which torch refuses to
        # unpickle under the default weights-only policy.
        torch.load = functools.partial(torch.load, weights_only=False)
        checkpoint = resolve_snapshot(spec)
        try:
            model, alphabet = fm.pretrained.rna_fm_t12(checkpoint)
        except Exception as error:  # noqa: BLE001 - loader failures are reported by alias
            raise AdapterError(
                f"{spec.alias}: cannot load RNA-FM ({type(error).__name__}: {str(error)[:300]})"
            ) from error

        resolved = resolve_device(device)
        model = model.to(resolved)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return cls(spec, model=model, alphabet=alphabet, device=resolved)

    def score_masked_batch(self, jobs: Sequence[VariantJob]) -> list[float]:
        """Score one batch of variants, masking each variant's sites jointly."""
        if not jobs:
            return []
        import torch

        data = [(f"job-{index}", job.window) for index, job in enumerate(jobs)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)
        for row, job in enumerate(jobs):
            for site in job.sites:
                tokens[row, site.window_position + 1] = self.alphabet.mask_idx

        with torch.inference_mode():
            logits = self.model(tokens)["logits"]
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        scores: list[float] = []
        for row, job in enumerate(jobs):
            total = 0.0
            for site in job.sites:
                position = site.window_position + 1
                total += float(
                    log_probs[row, position, self.alphabet.get_idx(site.mutant)]
                    - log_probs[row, position, self.alphabet.get_idx(site.wild_type)]
                )
            scores.append(total)
        return scores

    def masked_site_log_probs_batch(
        self, contexts: Sequence[str], offsets: Sequence[int], bases: Sequence[str]
    ) -> list[dict[str, float]]:
        """Mask exactly one position per context and read its per-base log probabilities.

        RNA-FM's batch converter emits ``<cls>`` before the sequence, so the masked
        nucleotide offset is shifted by one.
        """
        if not contexts:
            return []
        if len(contexts) != len(offsets):
            raise ValueError(f"{self.spec.alias}: {len(contexts)} contexts against {len(offsets)} offsets")
        import torch

        data = [(f"ctx-{index}", context) for index, context in enumerate(contexts)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)
        width = int(tokens.shape[1])

        positions: list[int] = []
        for row, offset in enumerate(offsets):
            position = offset + 1
            if offset < 0 or position >= width:
                positions.append(-1)
                continue
            positions.append(position)
            tokens[row, position] = self.alphabet.mask_idx

        with torch.inference_mode():
            log_probs = torch.log_softmax(self.model(tokens)["logits"].float(), dim=-1)

        resolved = {base: self.alphabet.get_idx(base) for base in bases}
        tables: list[dict[str, float]] = []
        for row, position in enumerate(positions):
            if position < 0:
                tables.append({})
                continue
            slab = log_probs[row, position]
            tables.append({base: float(slab[column]) for base, column in resolved.items()})
        return tables

    def window_log_probs_batch(self, windows: Sequence[str], bases: Sequence[str]) -> list[dict[str, list[float]]]:
        """Return one per-base log-probability table per window."""
        if not windows:
            return []
        import torch

        _, _, tokens = self.batch_converter([(f"wt-{index}", window) for index, window in enumerate(windows)])
        tokens = tokens.to(self.device)
        with torch.inference_mode():
            log_probs = torch.log_softmax(self.model(tokens)["logits"].float(), dim=-1)
        resolved = {base: self.alphabet.get_idx(base) for base in bases}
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
                "vocabulary_size": len(self.alphabet),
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
