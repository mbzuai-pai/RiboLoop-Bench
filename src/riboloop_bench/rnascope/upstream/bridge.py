"""Install a process-local RiboLoop bridge without changing RNA-Scope source."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from collections.abc import Callable, Iterator, MutableMapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from torch import Tensor, nn

from riboloop_bench.rnascope.upstream.contact import install_memory_efficient_contact_map

if TYPE_CHECKING:
    from riboloop_bench.rnascope.models.pooled import PooledAdapter
    from riboloop_bench.rnascope.models.riboloop import RiboLoopAdapter
    from riboloop_bench.rnascope.tokens import TokenCacheAdapter

    Adapter = RiboLoopAdapter | PooledAdapter | TokenCacheAdapter
    """Anything the trainers can embed with: the live model or a cache."""

RIBOLOOP_MODEL_NAME = "RiboLoop"
_adapter: Adapter | None = None
_original_tokenizer: Callable[[Any, str, int], tuple[Tensor, Tensor]] | None = None
_original_embedding: type[nn.Module] | None = None


class _ProtectedEnviron(MutableMapping[str, str]):
    def __init__(self, backing: MutableMapping[str, str]):
        self._backing = backing

    def __getitem__(self, key: str) -> str:
        return self._backing[key]

    def __setitem__(self, key: str, value: str) -> None:
        if key == "CUDA_VISIBLE_DEVICES":
            return
        if key == "WANDB_API_KEY" and self._backing.get(key):
            return
        self._backing[key] = value

    def __delitem__(self, key: str) -> None:
        del self._backing[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._backing)

    def __len__(self) -> int:
        return len(self._backing)


class _ProtectedOS:
    def __init__(self) -> None:
        self.environ = _ProtectedEnviron(os.environ)

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)


class _EmbeddingBridge(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.implementation: nn.Module
        if model_name == RIBOLOOP_MODEL_NAME:
            self.implementation = _require_adapter()
        else:
            if _original_embedding is None:
                raise RuntimeError("RNA-Scope embedding bridge was not installed")
            self.implementation = _original_embedding(model_name)

    def forward(self, input_tokens: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        result = self.implementation(input_tokens, attention_mask=attention_mask)
        if not isinstance(result, Tensor):
            raise TypeError("RNA-Scope embedding implementation did not return a tensor")
        return result


def _require_adapter() -> Adapter:
    if _adapter is None:
        raise RuntimeError("RiboLoop adapter is not configured for this process")
    return _adapter


def configure_adapter(adapter: Adapter) -> None:
    global _adapter
    _adapter = adapter


def _tokenizer_bridge(sequences: Any, model_name: str, max_length: int) -> tuple[Tensor, Tensor]:
    if model_name == RIBOLOOP_MODEL_NAME:
        return _require_adapter().tokenize_batch(sequences, max_length)
    if _original_tokenizer is None:
        raise RuntimeError("RNA-Scope tokenizer bridge was not installed")
    return _original_tokenizer(sequences, model_name, max_length)


def install_bridge(upstream_root: Path, adapter: Adapter) -> None:
    """Patch only imported symbols in this process; do not mutate the pinned snapshot at runtime."""
    global _original_embedding, _original_tokenizer
    root = str(upstream_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    configure_adapter(adapter)

    dataset_module = importlib.import_module("LoadingData.dataset")
    plm_module = importlib.import_module("language_models.pLMs")
    if _original_tokenizer is None:
        _original_tokenizer = dataset_module.__dict__["Tokenizer"]
    if _original_embedding is None:
        _original_embedding = plm_module.__dict__["Embedding"]
    dataset_module.__dict__["Tokenizer"] = _tokenizer_bridge
    plm_module.__dict__["Embedding"] = _EmbeddingBridge


def load_head(upstream_root: Path, head: str = "MLP") -> Any:
    """The released head class (``MLP``, ``CNN`` or ``ResNet``), loaded without importing unrelated tokenizers."""
    spec = importlib.util.spec_from_file_location("rnascope_pilot_heads", upstream_root / "modules/base.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the released RNA-Scope head")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, f"ClassificationHead_{head}")


def load_training_function(upstream_root: Path, function_name: str) -> Any:
    """Load one upstream trainer and protect worker GPU visibility from its hardcoded reset."""
    root = str(upstream_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    scripts_module = importlib.import_module("scripts")
    if function_name == "training_contact_map":
        install_memory_efficient_contact_map()
    function = getattr(scripts_module, function_name)
    owner: ModuleType = importlib.import_module(function.__module__)
    owner.__dict__["os"] = _ProtectedOS()
    return function
