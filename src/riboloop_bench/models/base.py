"""Shared adapter contract and loading helpers."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from riboloop_bench.models.spec import ModelSpec


class AdapterError(RuntimeError):
    """Raised when a model cannot be loaded or used under the locked protocol."""


DTYPES: dict[str, str] = {
    "float32": "float32",
    "bfloat16": "bfloat16",
    "float16": "float16",
}


def resolve_dtype(name: str) -> Any:
    """Resolve a dtype name to a torch dtype.

    Raises:
        AdapterError: On an unsupported name or a missing torch installation.
    """
    if name not in DTYPES:
        raise AdapterError(f"unsupported dtype {name!r}; expected one of {sorted(DTYPES)}")
    try:
        import torch
    except ImportError as error:  # pragma: no cover - exercised only without torch
        raise AdapterError("torch is required to resolve a dtype") from error
    return getattr(torch, name)


def dtype_kwargs(name: str) -> dict[str, Any]:
    """Return the load-time dtype keyword for the installed transformers version.

    transformers 5 renamed ``torch_dtype`` to ``dtype`` and warns on the old name. Sending
    the wrong one is not an error, it is silently ignored, which would load a large model
    in float32 and change both its memory footprint and its numerics.
    """
    try:
        import transformers
    except ImportError as error:  # pragma: no cover - exercised only without transformers
        raise AdapterError("transformers is required to resolve a load dtype") from error
    major = int(str(transformers.__version__).split(".", 1)[0])
    return {"dtype" if major >= 5 else "torch_dtype": resolve_dtype(name)}


def resolve_device(name: str | None = None, *, mps: bool = False) -> Any:
    """``name`` if given, else the visible CUDA accelerator, else (with ``mps``) Apple MPS when available, else CPU."""
    try:
        import torch
    except ImportError as error:  # pragma: no cover - exercised only without torch
        raise AdapterError("torch is required to resolve a device") from error
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if mps and torch.backends.mps.is_available() else "cpu")


def require_single_gpu() -> Any:
    """Return ``cuda:0`` when exactly one GPU is visible, as a scheduler-bound worker must see; fail otherwise."""
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count != 1:
        raise AdapterError(f"exactly one visible GPU is required, found {count}")
    return torch.device("cuda", 0)


def resolve_snapshot(spec: ModelSpec) -> str:
    """Resolve the weights location for a model.

    A local snapshot named by ``path_env`` wins, which is how a private path stays out of
    this repository while remaining reproducible. Without that variable the public
    ``source`` identity is returned and the loader may consult the Hugging Face cache.

    Raises:
        AdapterError: When neither a snapshot nor a public source is available.
    """
    if spec.path_env:
        value = os.environ.get(spec.path_env)
        if value:
            location = Path(value)
            if not location.exists():
                raise AdapterError(f"{spec.alias}: {spec.path_env} points at a missing snapshot")
            return str(location)
    if spec.source:
        return spec.source
    raise AdapterError(f"{spec.alias}: no snapshot environment variable and no public source")


class ModelAdapter(ABC):
    """Base class for every model adapter."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    @property
    def nucleotide_limit(self) -> int:
        """Native input budget in nucleotides, excluding boundary tokens."""
        return self.spec.nucleotide_limit

    @abstractmethod
    def safe_metadata(self) -> dict[str, Any]:
        """Return provenance fields that contain no path, host, or credential."""

    def close(self) -> None:
        """Release accelerator memory held by the adapter."""
        return None

    def _base_metadata(self) -> dict[str, Any]:
        return {
            "alias": self.spec.alias,
            "family": self.spec.family,
            "scoring_mode": self.spec.scoring_mode,
            "revision": self.spec.revision,
            "nucleotide_limit": self.spec.nucleotide_limit,
            "alphabet": self.spec.alphabet,
            "dtype": self.spec.dtype,
            "inference_k": self.spec.inference_k,
            "frozen": True,
        }
