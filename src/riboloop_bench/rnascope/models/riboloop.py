"""Frozen Hugging Face adapter for nucleotide-aligned RiboLoop embeddings."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

TOKEN_ENV = "HF_TOKEN"
"""Variable holding an optional Hugging Face token."""


@dataclass(frozen=True)
class RiboLoopRuntimeConfig:
    """Private runtime inputs required to load one immutable model snapshot."""

    model_name_or_path: str = field(repr=False)
    revision: str
    inference_k: int
    hf_token: str | None = field(default=None, repr=False)
    local_files_only: bool = True
    max_nucleotide_length: int | None = None

    @classmethod
    def from_environment(
        cls,
        *,
        model_path_env: str | None,
        revision: str,
        inference_k: int,
        max_nucleotide_length: int | None = None,
        default_model_id: str | None = None,
    ) -> RiboLoopRuntimeConfig:
        """Resolve the model location from ``model_path_env``, else the published Hub ID.

        Args:
            model_path_env: Variable holding a local snapshot directory or a Hub model ID.
            revision: Immutable model revision (commit hash).
            inference_k: Loop count passed as ``k=`` to every forward.
            max_nucleotide_length: Optional nucleotide limit; inferred from the model when ``None``.
            default_model_id: Public Hub ID used when ``model_path_env`` is unset.
        """
        model_name_or_path = (os.environ.get(model_path_env) if model_path_env else None) or default_model_id
        if not model_name_or_path:
            raise RuntimeError(f"Required model-path environment variable is unset: {model_path_env}")
        return cls(
            model_name_or_path=model_name_or_path,
            revision=revision,
            inference_k=inference_k,
            hf_token=os.environ.get(TOKEN_ENV),
            local_files_only=(
                os.environ.get("HF_HUB_OFFLINE", "0") == "1" or Path(model_name_or_path).expanduser().exists()
            ),
            max_nucleotide_length=max_nucleotide_length,
        )


class RiboLoopAdapter(nn.Module):
    """Load RiboLoop through Transformers and emit one embedding per nucleotide.

    RNA-Scope's collators return two tensors. For RiboLoop, the second tensor is
    an alignment mask: 0 denotes padding, 1 a nucleotide, and 2 a special token.
    Forward uses it as the model attention mask, removes special-token states,
    left-aligns nucleotide states, and updates the mask in place to the aligned
    binary RNA-Scope mask.
    """

    def __init__(
        self, model: nn.Module, tokenizer: Any, *, revision: str, max_nucleotide_length: int, inference_k: int
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.revision = revision
        self.max_nucleotide_length = max_nucleotide_length
        self.inference_k = inference_k
        self.special_token_count = int(tokenizer.num_special_tokens_to_add(pair=False))
        self.hidden_size = self._resolve_hidden_size(model)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

    @classmethod
    def from_pretrained(cls, config: RiboLoopRuntimeConfig) -> RiboLoopAdapter:
        """Load a frozen adapter from an HF ID or a pre-downloaded local snapshot."""
        from transformers import AutoModel, AutoTokenizer

        common: dict[str, Any] = {
            "revision": config.revision,
            "trust_remote_code": True,
            "token": config.hf_token,
            "local_files_only": config.local_files_only,
        }
        tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            config.model_name_or_path, **common
        )
        model = AutoModel.from_pretrained(config.model_name_or_path, **common)
        maximum = config.max_nucleotide_length or cls._resolve_maximum_length(model, tokenizer)
        return cls(
            model, tokenizer, revision=config.revision, max_nucleotide_length=maximum, inference_k=config.inference_k
        )

    @staticmethod
    def _resolve_hidden_size(model: nn.Module) -> int:
        config = getattr(model, "config", None)
        for name in ("hidden_size", "d_model", "embed_dim", "embedding_size"):
            value = getattr(config, name, None)
            if isinstance(value, int) and value > 0:
                return value
        raise RuntimeError("Unable to resolve the RiboLoop hidden size from the HF model config")

    @staticmethod
    def _resolve_maximum_length(model: nn.Module, tokenizer: Any) -> int:
        config = getattr(model, "config", None)
        encoded_maximum = getattr(config, "max_position_embeddings", None)
        if not isinstance(encoded_maximum, int) or encoded_maximum <= 0:
            encoded_maximum = getattr(tokenizer, "model_max_length", None)
        if not isinstance(encoded_maximum, int) or encoded_maximum <= 0 or encoded_maximum > 10**7:
            raise RuntimeError("Unable to resolve the maximum encoded length for RiboLoop")
        special_count = int(tokenizer.num_special_tokens_to_add(pair=False))
        maximum = encoded_maximum - special_count
        if maximum <= 0:
            raise RuntimeError("RiboLoop maximum length is not larger than its special-token count")
        return maximum

    def train(self, mode: bool = True) -> RiboLoopAdapter:
        """Keep the frozen backbone in evaluation mode even when wrappers call train()."""
        super().train(False)
        self.model.eval()
        return self

    def tokenize_batch(self, sequences: Sequence[str], max_length: int) -> tuple[Tensor, Tensor]:
        """Tokenize an RNA-Scope batch and prove one token maps to each nucleotide."""
        normalized = [str(sequence).upper().replace("T", "U")[:max_length] for sequence in sequences]
        if any(len(sequence) > self.max_nucleotide_length for sequence in normalized):
            raise ValueError(
                f"RNA-Scope produced a sequence longer than the RiboLoop limit "
                f"({self.max_nucleotide_length} nucleotides)"
            )
        encoded: Mapping[str, Tensor] = self.tokenizer(
            normalized,
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_attention_mask=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"]
        model_attention = encoded["attention_mask"].to(dtype=torch.bool)
        special_mask = encoded.get("special_tokens_mask")
        if special_mask is None:
            special_ids = torch.tensor(
                sorted(set(int(value) for value in self.tokenizer.all_special_ids)),
                device=input_ids.device,
            )
            special_mask = torch.isin(input_ids, special_ids).to(dtype=torch.long)
        special = special_mask.to(dtype=torch.bool) & model_attention
        nucleotide = model_attention & ~special
        observed = nucleotide.sum(dim=1).tolist()
        expected = [len(sequence) for sequence in normalized]
        if observed != expected:
            raise ValueError(
                "RiboLoop tokenizer is not nucleotide aligned: "
                f"expected nucleotide counts {expected}, observed {observed}"
            )

        target_encoded_width = max_length + self.special_token_count
        if input_ids.shape[1] > target_encoded_width:
            raise ValueError(
                f"RiboLoop tokenizer produced {input_ids.shape[1]} encoded positions for a "
                f"{max_length}-nucleotide RNA-Scope batch"
            )
        padding = target_encoded_width - input_ids.shape[1]
        if padding:
            pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
            if not isinstance(pad_token_id, int):
                raise RuntimeError("RiboLoop tokenizer requires an integer pad_token_id")
            input_ids = torch.nn.functional.pad(input_ids, (0, padding), value=pad_token_id)
            model_attention = torch.nn.functional.pad(model_attention, (0, padding), value=False)
            special = torch.nn.functional.pad(special, (0, padding), value=False)
            nucleotide = torch.nn.functional.pad(nucleotide, (0, padding), value=False)
        alignment_mask = nucleotide.to(dtype=torch.long) + special.to(dtype=torch.long) * 2
        return input_ids, alignment_mask

    @staticmethod
    def _last_hidden_state(outputs: Any) -> Tensor:
        value = getattr(outputs, "last_hidden_state", None)
        if isinstance(value, Tensor):
            return value
        hidden_states = getattr(outputs, "hidden_states", None)
        if isinstance(hidden_states, tuple | list) and hidden_states and isinstance(hidden_states[-1], Tensor):
            return hidden_states[-1]
        if isinstance(outputs, Mapping):
            candidate = outputs.get("last_hidden_state")
            if isinstance(candidate, Tensor):
                return candidate
        if isinstance(outputs, tuple | list) and outputs and isinstance(outputs[0], Tensor):
            return outputs[0]
        raise RuntimeError("RiboLoop HF output does not contain a hidden-state tensor")

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if attention_mask is None:
            raise ValueError("RiboLoop requires the adapter alignment mask")
        values = set(int(value) for value in torch.unique(attention_mask).detach().cpu().tolist())
        if not values.issubset({0, 1, 2}):
            raise ValueError(f"Invalid RiboLoop alignment-mask values: {sorted(values)}")

        nucleotide_mask = attention_mask.eq(1)
        model_attention = attention_mask.ne(0).to(dtype=torch.long)
        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=model_attention,
                k=self.inference_k,
            )
            hidden = self._last_hidden_state(outputs)

        if hidden.shape[:2] != input_ids.shape:
            raise RuntimeError(
                f"RiboLoop hidden-state shape {tuple(hidden.shape[:2])} does not match "
                f"input shape {tuple(input_ids.shape)}"
            )
        counts = nucleotide_mask.sum(dim=1)
        width = input_ids.shape[1] - self.special_token_count
        if width < int(counts.max().item() if counts.numel() else 0):
            raise RuntimeError("RiboLoop aligned width is shorter than the nucleotide count")
        aligned = hidden.new_zeros((hidden.shape[0], width, hidden.shape[-1]))
        aligned_mask = attention_mask.new_zeros((hidden.shape[0], width))
        for row, count_tensor in enumerate(counts):
            count = int(count_tensor.item())
            selected = hidden[row][nucleotide_mask[row]]
            if selected.shape[0] != count:
                raise RuntimeError("Special-token removal changed the nucleotide count")
            aligned[row, :count] = selected
            aligned_mask[row, :count] = 1

        attention_mask.resize_(aligned_mask.shape).copy_(aligned_mask)
        return aligned

    def safe_provenance(self) -> dict[str, Any]:
        """Return model metadata that contains no model ID, path, token, or host."""
        return {
            "adapter": "RiboLoopAdapter",
            "model_revision": self.revision,
            "hidden_size": self.hidden_size,
            "max_nucleotide_length": self.max_nucleotide_length,
            "inference_k": self.inference_k,
            "frozen": True,
        }
