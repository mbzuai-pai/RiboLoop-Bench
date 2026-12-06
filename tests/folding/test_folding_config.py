"""The registry pins the operating points that produced the reported numbers."""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.common.config import ConfigError
from riboloop_bench.folding import config
from riboloop_bench.folding.upstream import DEFAULT_UPSTREAM, UpstreamNotFoundError, require_upstream, upstream_root

ALPHA_10M = (None, "mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base", "34277cf309f7427a928a642f816e6e9367040cb6")
ALPHA_100M = (None, "mbzuai-pai-lab/RiboLoop-FM-100M-Alpha-Base", "a7371b39f444dce996940801c5fc9c5b0658c8ce")

#: Every entry of configs/folding/benchmark.yaml, resolved:
#: (dedicated loader or None for the shared model layer, weights, revision, K, embedding batch, checkpoint folder).
SNAPSHOT = {
    "Riboloop-10M-Base": (*ALPHA_10M, 12, 8, "Riboloop-10M-Base"),
    "Riboloop-100M-Base": (*ALPHA_100M, 8, 4, "Riboloop-100M-Base"),
    "Riboloop-100M-Base-K12": (*ALPHA_100M, 12, 4, "Riboloop-100M-Base"),
    "GB.RNA-650M": ("gbrna", "genbio-ai/GB.RNA-650M", None, None, 4, "GB.RNA-650M"),
    "GB.RNA-1.6B": ("gbrna", "genbio-ai/GB.RNA-1.6B", None, None, 4, "GB.RNA-1.6B"),
    "RIBOSPAN-1K-15": (None, "SII-GAIR-NLP/RIBOSPAN-1K-15", None, None, 4, "RIBOSPAN-1K-15"),
    "RIBOSPAN-1K-40": (None, "SII-GAIR-NLP/RIBOSPAN-1K-40", None, None, 4, "RIBOSPAN-1K-40"),
    "RIBOSPAN-10K-15": (None, "SII-GAIR-NLP/RIBOSPAN-10K-15", None, None, 4, "RIBOSPAN-10K-15"),
}


def test_registry_resolves_to_the_reported_operating_points() -> None:
    resolved = {
        name: (m.loader, m.card.source, m.card.revision, m.card.inference_k, m.batch_size, m.checkpoint_dir)
        for name, m in config.registry().items()
    }
    assert resolved == SNAPSHOT
    assert list(resolved) == list(SNAPSHOT)


def test_training_protocol() -> None:
    assert config.training_defaults() == {"batch_size": 4, "epochs": 15, "learning_rate": 1e-4, "seed": 42}


def test_unknown_model_is_reported() -> None:
    with pytest.raises(KeyError, match="Unknown folding model"):
        config.model_config("RNA-FM")


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"name": "M", "card": "10M-Alpha", "loader": "riboloop", "batch_size": 4}, "loader must be"),
        ({"name": "M", "card": "GB.RNA-650M", "loader": "esm", "batch_size": 4}, "loader must be"),
        ({"name": "M", "card": "GB.RNA-650M", "loader": "gbrna", "batch_size": 4, "dtype": "bf16"}, "unknown keys"),
        ({"name": "M", "card": "GB.RNA-650M", "loader": "gbrna"}, "batch_size"),
    ],
)
def test_malformed_entries_are_rejected(entry: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        config.registry({"models": [entry]})


def test_constants() -> None:
    assert config.MODELS == ("Riboloop-10M-Base", "Riboloop-100M-Base")
    assert len(config.FAMILIES) == 9
    assert config.DATASETS == ("ArchiveII", "bpRNA", "PDB-RNA")


def test_upstream_location_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RIBOLOOP_FOLDING_UPSTREAM", raising=False)
    assert upstream_root() == DEFAULT_UPSTREAM.resolve()
    monkeypatch.setenv("RIBOLOOP_FOLDING_UPSTREAM", str(tmp_path))
    assert upstream_root() == tmp_path.resolve()
    assert upstream_root(tmp_path / "other") == (tmp_path / "other").resolve()


def test_missing_upstream_explains_how_to_fetch(tmp_path: Path) -> None:
    with pytest.raises(UpstreamNotFoundError, match="riboloop-bench folding fetch"):
        require_upstream(tmp_path)
