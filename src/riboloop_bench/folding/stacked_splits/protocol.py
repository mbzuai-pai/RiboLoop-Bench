"""The recipe of the stacked splits (``configs/folding/stacked_splits.yaml``)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from riboloop_bench.common.config import load_yaml
from riboloop_bench.common.paths import repository_root

CONFIG_ENV = "RIBOLOOP_STACKED_SPLITS_CONFIG"
DEFAULT_CONFIG = repository_root() / "configs" / "folding" / "stacked_splits.yaml"


def load_protocol(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load the recipe from ``path``, else ``$RIBOLOOP_STACKED_SPLITS_CONFIG``, else the repository config."""
    return load_yaml(Path(path or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG))
