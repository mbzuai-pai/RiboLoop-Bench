"""Original ERNIE-RNA and HydraRNA checkpoints through their Fairseq implementations."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from riboloop_bench.models.base import ModelAdapter, resolve_snapshot
from riboloop_bench.models.masked_lm import fold_alphabet
from riboloop_bench.models.spec import ModelSpec


def ernie_pair_bias(tokens: Tensor) -> Tensor:
    """Official base_range=1 prior: AU=2, GC=3, GU=0.8; masked sites contribute zero.

    ERNIE-RNA's dictionary uses G=4, A=5, U=6, C=7. Build the prior after masking,
    so the scored nucleotide cannot leak through the secondary input.
    """
    left, right = tokens.unsqueeze(2), tokens.unsqueeze(1)
    au = ((left == 5) & (right == 6)) | ((left == 6) & (right == 5))
    gc = ((left == 4) & (right == 7)) | ((left == 7) & (right == 4))
    gu = ((left == 4) & (right == 6)) | ((left == 6) & (right == 4))
    return (2.0 * au + 3.0 * gc + 0.8 * gu).unsqueeze(-1)


class FairseqRNAAdapter(ModelAdapter):
    """Load the original MLM head and mask one site per mutant context."""

    def __init__(self, spec: ModelSpec, model: Any, dictionary: Any, device: str) -> None:
        super().__init__(spec)
        self.model = model
        self.dictionary = dictionary
        self.device = torch.device(device)
        if dictionary.index("<mask>") == dictionary.unk():
            raise ValueError("The pretrained dictionary has no mask token")

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> FairseqRNAAdapter:
        hydra_root = Path(os.environ["HYDRARNA_ROOT"])
        sys.path.insert(0, str(hydra_root / "fairseq"))
        if spec.family == "ernierna":
            source = Path(os.environ["ERNIERNA_ROOT"])
            sys.path.insert(0, str(source))
            importlib.import_module("src.ernie_rna.tasks.ernie_rna")
            importlib.import_module("src.ernie_rna.models.ernie_rna")
            importlib.import_module("src.ernie_rna.criterions.ernie_rna")
        from fairseq import checkpoint_utils

        checkpoint = Path(resolve_snapshot(spec))
        models, _, task = checkpoint_utils.load_model_ensemble_and_task(
            [str(checkpoint)], arg_overrides={"data": str(checkpoint.parent / "dict")}
        )
        model = models[0].eval().requires_grad_(False).to(device or "cuda")
        if spec.family == "hydrarna":
            model.to(dtype=torch.bfloat16)
        return cls(spec, model, task.source_dictionary, device or "cuda")

    def _tokens(self, sequences: Sequence[str]) -> Tensor:
        dictionary = self.dictionary
        rows = [
            [
                dictionary.bos(),
                *[dictionary.index(base) for base in fold_alphabet(seq, self.spec.alphabet)],
                dictionary.eos(),
            ]
            for seq in sequences
        ]
        width = max(map(len, rows))
        return torch.tensor([row + [dictionary.pad()] * (width - len(row)) for row in rows], device=self.device)

    def masked_site_log_probs_batch(
        self, contexts: Sequence[str], offsets: Sequence[int], bases: Sequence[str]
    ) -> list[dict[str, float]]:
        tokens = self._tokens(contexts)
        rows = torch.arange(len(contexts), device=self.device)
        positions = torch.tensor(offsets, device=self.device) + 1
        tokens[rows, positions] = self.dictionary.index("<mask>")
        kwargs = {}
        if self.spec.family == "ernierna":
            kwargs = {"twod_tokens": ernie_pair_bias(tokens), "is_twod": True}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(tokens, **kwargs)[0]
        indices = [self.dictionary.index(fold_alphabet(base, self.spec.alphabet)) for base in bases]
        values = logits[rows, positions].float().log_softmax(-1)[:, indices].cpu().tolist()
        return [dict(zip(bases, row, strict=True)) for row in values]

    @torch.inference_mode()
    def nucleotide_states(self, sequences: list[str], *, precision: str = "bfloat16") -> list[Tensor]:
        if precision != "bfloat16":
            raise ValueError(f"{self.spec.alias}: Fairseq models run in bfloat16 only")
        # Hydra's bidirectional state scan is affected by right padding. Run full sequences separately.
        output = []
        for sequence in sequences:
            tokens = self._tokens([sequence])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if self.spec.family == "hydrarna":
                    hidden = self.model(tokens, features_only=True)[0]
                else:
                    _, _, extra = self.model.encoder(
                        tokens, twod_tokens=ernie_pair_bias(tokens), is_twod=True, extra_only=True
                    )
                    hidden = extra["inner_states"][-1].transpose(0, 1)
            output.append(hidden[0, 1 : len(sequence) + 1].float().cpu())
        return output

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()

    def safe_metadata(self) -> dict[str, Any]:
        metadata = self._base_metadata()
        if self.spec.family == "hydrarna":
            metadata["dtype"] = "bfloat16"
        return metadata
