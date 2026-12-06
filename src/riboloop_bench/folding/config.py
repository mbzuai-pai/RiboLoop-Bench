"""Benchmark constants and the registry ``configs/folding/benchmark.yaml``: shipped operating points, head training."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from riboloop_bench.common.config import ConfigError, load_yaml, require_mapping, require_positive_int, require_sequence
from riboloop_bench.common.paths import repository_root
from riboloop_bench.folding.stacked_splits.constants import LEVELS
from riboloop_bench.models.cards import ModelCard, card_for

CONFIG_ENV = "RIBOLOOP_FOLDING_CONFIG"
DEFAULT_CONFIG = repository_root() / "configs" / "folding" / "benchmark.yaml"

#: The two default RiboLoop operating points of the registry (10M at K=12, 100M at K=8).
MODELS = ("Riboloop-10M-Base", "Riboloop-100M-Base")
#: Embedding datasets; bpRNA covers both TS0 and bpRNA-new.
DATASETS = ("ArchiveII", "bpRNA", "PDB-RNA")
#: ArchiveII leave-one-family-out holdouts, in the released order.
FAMILIES = ("5s", "tmRNA", "tRNA", "srp", "grp1", "RNaseP", "23s", "telomerase", "16s")
#: Training units; each trains one predictor.
UNITS = ("archiveii-kfold", "archiveii-famfold", "bprna", "pdb-rna")
#: Optional units on the stacked 2D splits, one per level.
STACKED_UNITS = tuple(f"stacked-{level}" for level in LEVELS)
#: Unit selections: the released units, the stacked ones, or both.
TRACKS = ("standard", "stacked", "all")
#: Environment variable that overrides the stacked splits table.
STACKED_SPLITS_ENV = "RIBOLOOP_STACKED_SPLITS"
#: Released stacked splits table.
DEFAULT_STACKED_SPLITS = repository_root() / "configs" / "folding" / "stacked_splits_data" / "splits.csv"
#: Dedicated loaders; ``gbrna`` runs ModelGenerator's GB.RNA classes. Entries without one use the shared model layer.
LOADERS = ("gbrna",)
_ENTRY_KEYS = {"name", "card", "inference_k", "loader", "batch_size", "checkpoint_dir"}
#: ``summarize`` outputs for the standard tracks; the stacked tracks have ``stacked_per_rna_scores.csv`` and
#: ``stacked_leaderboard.csv``.
PER_RNA_SCORES = "per_rna_scores.csv"
FAMILY_SCORES = "archiveii_family_scores.csv"
LEADERBOARD = "leaderboard.csv"
FAMILY_LEADERBOARD = "archiveii_family_leaderboard.csv"


def summary_file(summary_dir: Path, name: str) -> Path:
    """The summary file ``name`` in ``summary_dir``."""
    path = Path(summary_dir) / name
    return path


@dataclass(frozen=True)
class FoldingModel:
    """One registry entry: a model card at its operating point, and how it is embedded.

    Attributes:
        name: Prefix of the embedding files (``<name>_<dataset>.h5``) and the model name in result tables.
        card: The model card with the entry's ``inference_k``; its ``source`` and ``revision`` locate the weights.
        loader: One of :data:`LOADERS`, or ``None`` for the shared model layer in float32.
        batch_size: Sequences per embedding forward pass.
        checkpoint_dir: Folder of the local checkpoint under ``--model-root``.
    """

    name: str
    card: ModelCard
    loader: str | None
    batch_size: int
    checkpoint_dir: str


def config_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Return the registry path: ``path``, else ``$RIBOLOOP_FOLDING_CONFIG``, else the default."""
    return Path(path or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG)


def stacked_splits_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Return the stacked splits table: ``path``, else ``$RIBOLOOP_STACKED_SPLITS``, else the one in the repo."""
    return Path(path or os.environ.get(STACKED_SPLITS_ENV) or DEFAULT_STACKED_SPLITS)


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load the registry (a ``models`` list and a ``training`` mapping); see :func:`config_path`."""
    return load_yaml(config_path(path))


def _model(value: Any, where: str) -> FoldingModel:
    entry = require_mapping(value, where)
    unknown = set(entry) - _ENTRY_KEYS
    if unknown or "name" not in entry:
        raise ConfigError(f"{where}: needs a name; unknown keys {sorted(unknown)}")
    loader = entry.get("loader")
    if loader is not None and loader not in LOADERS:
        raise ConfigError(f"{where}: loader must be one of {', '.join(LOADERS)}, or left out")
    name = str(entry["name"])
    batch_size = require_positive_int(entry.get("batch_size"), f"{where}.batch_size")
    return FoldingModel(name, card_for(entry), loader, batch_size, str(entry.get("checkpoint_dir", name)))


def registry(config: dict[str, Any] | None = None) -> dict[str, FoldingModel]:
    """Every registry model by name, resolved against its card.

    Raises:
        ConfigError: For a malformed entry or a duplicate name.
        CardError: For an unknown card.
    """
    document = config if config is not None else load_config()
    models: dict[str, FoldingModel] = {}
    for index, entry in enumerate(require_sequence(document.get("models"), "models")):
        model = _model(entry, f"models[{index}]")
        if model.name in models:
            raise ConfigError(f"duplicate model name {model.name!r}")
        models[model.name] = model
    return models


def model_config(name: str, config: dict[str, Any] | None = None) -> FoldingModel:
    """Return one registry model.

    Args:
        name: Model or operating-point name, e.g. ``Riboloop-100M-Base-K12``.
        config: Parsed registry; loaded from the default location when ``None``.

    Raises:
        KeyError: If the model is not in the registry.
    """
    models = registry(config)
    if name not in models:
        raise KeyError(f"Unknown folding model {name!r}; known: {', '.join(sorted(models))}")
    return models[name]


def training_defaults(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the predictor training settings (batch size, epochs, learning rate, seed)."""
    return dict(require_mapping((config if config is not None else load_config()).get("training"), "training"))
