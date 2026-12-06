"""Autoregressive adapters for causal genomic language models.

A causal model cannot supply a masked marginal, so RNAGym scores it by the mean per-token
log probability of the whole mutated sequence. Two adapters implement that: a generic
Hugging Face causal-LM path, and an Evo 2 path that prefers the upstream ``evo2`` package
because its Blackwell-era kernels and vocabulary handling are not reachable through the
plain ``AutoModelForCausalLM`` interface.

Both fold ``U`` to ``T`` upstream of the tokenizer, matching the published Evo protocol,
and both score one length group at a time so no padding enters a per-token mean.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from riboloop_bench.models.base import AdapterError, ModelAdapter, dtype_kwargs, resolve_device, resolve_snapshot
from riboloop_bench.models.spec import ModelSpec


class CausalMeanLogLikAdapter(ModelAdapter):
    """Score sequences with a Hugging Face causal language model."""

    def __init__(self, spec: ModelSpec, *, model: Any, tokenizer: Any, device: Any) -> None:
        super().__init__(spec)
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> CausalMeanLogLikAdapter:
        """Load a causal LM from its snapshot or public source."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise AdapterError(f"{spec.alias}: transformers is required") from error

        location = resolve_snapshot(spec)
        options: dict[str, Any] = {"trust_remote_code": True}
        if spec.revision:
            options["revision"] = spec.revision
        try:
            tokenizer = AutoTokenizer.from_pretrained(location, **options)  # type: ignore[no-untyped-call]
            model = AutoModelForCausalLM.from_pretrained(location, **dtype_kwargs(spec.dtype), **options)
        except Exception as error:  # noqa: BLE001 - loader failures are reported by alias
            raise AdapterError(
                f"{spec.alias}: cannot load causal LM ({type(error).__name__}: {str(error)[:300]})"
            ) from error

        resolved = resolve_device(device)
        model = model.to(resolved)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return cls(spec, model=model, tokenizer=tokenizer, device=resolved)

    def score_sequences(self, sequences: Sequence[str]) -> list[float]:
        """Return the mean per-token log probability of each sequence.

        The batch must be length-uniform; :mod:`riboloop_bench.rnagym.scoring` guarantees that,
        and it is re-checked here because a padded batch would silently bias the mean.
        """
        if not sequences:
            return []
        lengths = {len(sequence) for sequence in sequences}
        if len(lengths) != 1:
            raise AdapterError(f"{self.spec.alias}: a mean log-likelihood batch must be length-uniform, got {lengths}")

        import torch

        encoded = self.tokenizer(list(sequences), return_tensors="pt", add_special_tokens=True)
        input_ids = encoded["input_ids"].to(self.device)
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
            log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            targets = input_ids[:, 1:]
            gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            means = gathered.mean(dim=-1)
        return [float(value) for value in means.cpu()]

    def safe_metadata(self) -> dict[str, Any]:
        """Return provenance for this adapter."""
        metadata = self._base_metadata()
        metadata.update({"adapter": type(self).__name__, "reduction": "mean per-token log probability"})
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


def _staged_checkpoint(spec: ModelSpec) -> str | None:
    """Return the staged Evo 2 checkpoint file, if one is available locally.

    The snapshot variable may name either the checkpoint file or the directory holding it,
    so both are accepted; a directory with exactly one ``.pt`` resolves to that file.
    """
    import os

    if not spec.path_env:
        return None
    value = os.environ.get(spec.path_env)
    if not value:
        return None
    location = Path(value)
    if location.is_file():
        return str(location)
    if location.is_dir():
        candidates = sorted(location.glob("*.pt"))
        if len(candidates) == 1:
            return str(candidates[0])
        if len(candidates) > 1:
            raise AdapterError(
                f"{spec.alias}: {spec.path_env} holds {len(candidates)} .pt files; name the checkpoint directly"
            )
    raise AdapterError(f"{spec.alias}: {spec.path_env} points at neither a checkpoint file nor a directory")


class Evo2Adapter(ModelAdapter):
    """Score sequences with an Evo 2 checkpoint through the upstream ``evo2`` package."""

    def __init__(self, spec: ModelSpec, *, runner: Any, checkpoint: str, local_path: str | None = None) -> None:
        super().__init__(spec)
        self.runner = runner
        self.checkpoint = checkpoint
        self.local_path = local_path

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> Evo2Adapter:
        """Load an Evo 2 checkpoint, preferring a staged local file.

        ``Evo2`` takes a canonical model name plus an optional ``local_path``. Without the
        path it consults its own cache and otherwise re-downloads the checkpoint, which for
        these variants is roughly fourteen gigabytes each — so a staged file must be handed
        over explicitly rather than merely existing on disk.

        Vortex places the model on the accelerator itself, so ``device`` is accepted for
        interface symmetry and deliberately not applied.

        Raises:
            AdapterError: When the ``evo2`` package cannot be imported or the checkpoint
                fails to initialize. The package imports FlashAttention unconditionally, and
                its availability is architecture-specific, which is why these entries require
                a recorded runtime preflight.
        """
        try:
            from evo2 import Evo2
        except ImportError as error:
            raise AdapterError(
                f"{spec.alias}: the evo2 package is not importable. Note that it pulls in vortex, "
                "which imports FlashAttention at module load, so a build for this accelerator is "
                f"required even though Transformer Engine is not ({error})"
            ) from error

        # The canonical name comes from the public identity; the staged file, when present,
        # comes from the snapshot path.
        checkpoint = (spec.source or "").rstrip("/").split("/")[-1]
        local_path = _staged_checkpoint(spec)
        try:
            runner = Evo2(checkpoint, local_path=local_path) if local_path else Evo2(checkpoint)
        except Exception as error:  # noqa: BLE001 - initialization failures are reported by alias
            raise AdapterError(
                f"{spec.alias}: cannot initialize Evo 2 ({type(error).__name__}: {str(error)[:300]})"
            ) from error
        return cls(spec, runner=runner, checkpoint=checkpoint, local_path=local_path)

    def score_sequences(self, sequences: Sequence[str]) -> list[float]:
        """Return the mean per-token log probability of each sequence.

        The batch size is passed through explicitly: ``score_sequences`` defaults to one, so
        omitting it would silently discard the tuned batch size and score one sequence at a
        time.
        """
        if not sequences:
            return []
        scorer = getattr(self.runner, "score_sequences", None)
        if callable(scorer):
            values = scorer(list(sequences), batch_size=len(sequences))
            return [float(value) for value in values]
        return self._score_by_forward(sequences)

    def _score_by_forward(self, sequences: Sequence[str]) -> list[float]:
        """Fall back to an explicit forward pass when the package exposes no scorer."""
        import torch

        model = getattr(self.runner, "model", None)
        tokenizer = getattr(self.runner, "tokenizer", None)
        if model is None or tokenizer is None:
            raise AdapterError(
                f"{self.spec.alias}: the evo2 runner exposes neither score_sequences nor model/tokenizer"
            )

        scores: list[float] = []
        for sequence in sequences:
            token_ids = tokenizer.tokenize(sequence)
            input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=next(model.parameters()).device)
            with torch.inference_mode():
                outputs = model(input_ids)
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)
                targets = input_ids[:, 1:]
                gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                scores.append(float(gathered.mean()))
        return scores

    def safe_metadata(self) -> dict[str, Any]:
        """Return provenance for this adapter."""
        metadata = self._base_metadata()
        metadata.update(
            {
                "adapter": type(self).__name__,
                "checkpoint": self.checkpoint,
                "reduction": "mean per-token log probability",
                "staged_locally": self.local_path is not None,
            }
        )
        return metadata

    def close(self) -> None:
        """Drop references and empty the accelerator cache."""
        self.runner = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover - exercised only without torch
            return
