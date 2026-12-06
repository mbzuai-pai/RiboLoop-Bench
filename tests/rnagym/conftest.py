"""Shared fixtures and fake adapters.

The CPU suite never loads real weights. Every scoring test drives the protocol through a
deterministic fake so that a protocol regression is caught in milliseconds rather than
after a model download.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from riboloop_bench.common.paths import vendor_root  # noqa: E402
from riboloop_bench.rnagym.assays import AssayReference  # noqa: E402
from riboloop_bench.rnagym.scoring import VariantJob  # noqa: E402


@pytest.fixture
def repo_root() -> Path:
    """Repository root."""
    return REPO_ROOT


@pytest.fixture
def configs(repo_root: Path) -> Path:
    """Portable configuration directory of the RNAGym benchmark."""
    return repo_root / "configs" / "rnagym"


@pytest.fixture
def rnagym_checkout() -> Path:
    """Pinned RNAGym checkout; ``RIBOLOOP_BENCH_VENDOR`` overrides the vendor directory."""
    return vendor_root() / "RNAGym"


class FakeMaskedScorer:
    """A masked scorer whose score is a deterministic function of the requested sites.

    The value is the count of mutated sites plus a tenth of the first site's position, so a
    test can assert that the protocol reached the right positions of the right window
    without asserting on a model's numbers.
    """

    def __init__(self, nucleotide_limit: int = 1022) -> None:
        self._limit = nucleotide_limit
        self.batches: list[list[VariantJob]] = []

    @property
    def nucleotide_limit(self) -> int:
        """Nucleotide budget."""
        return self._limit

    def score_masked_batch(self, jobs: Sequence[VariantJob]) -> list[float]:
        """Return one deterministic value per job."""
        self.batches.append(list(jobs))
        return [len(job.sites) + job.sites[0].window_position / 10.0 for job in jobs]


class FakeSequenceScorer:
    """A sequence scorer whose score is the negated fraction of guanine."""

    def __init__(self, nucleotide_limit: int = 8192) -> None:
        self._limit = nucleotide_limit
        self.calls: list[list[str]] = []

    @property
    def nucleotide_limit(self) -> int:
        """Nucleotide budget."""
        return self._limit

    def score_sequences(self, sequences: Sequence[str]) -> list[float]:
        """Return one deterministic value per sequence."""
        self.calls.append(list(sequences))
        return [-sequence.count("G") / max(len(sequence), 1) for sequence in sequences]


class FakeWildTypeScorer:
    """A wild-type scorer returning deterministic tables, recording every batch it received."""

    def __init__(self, nucleotide_limit: int = 1022) -> None:
        self._limit = nucleotide_limit
        self.windows: list[str] = []
        self.batches: list[int] = []

    @property
    def nucleotide_limit(self) -> int:
        """Nucleotide budget."""
        return self._limit

    def window_log_probs_batch(self, windows, bases):  # noqa: ANN001, ANN201
        """Return one table per window; values encode base identity and position."""
        self.windows.extend(windows)
        self.batches.append(len(windows))
        return [
            {
                base: [-(index + 1) - position / 1000.0 for position in range(len(window))]
                for index, base in enumerate(bases)
            }
            for window in windows
        ]


@pytest.fixture
def fake_wild_type() -> FakeWildTypeScorer:
    """A wild-type scorer fake."""
    return FakeWildTypeScorer()


@pytest.fixture
def fake_masked() -> FakeMaskedScorer:
    """A masked scorer fake."""
    return FakeMaskedScorer()


@pytest.fixture
def fake_sequence() -> FakeSequenceScorer:
    """A sequence scorer fake."""
    return FakeSequenceScorer()


@pytest.fixture
def reference() -> AssayReference:
    """A short synthetic assay reference."""
    sequence = "ACGUACGUACGUACGUACGU"
    return AssayReference(
        dms_id="Synthetic_2026_ribozyme",
        rna_type="Ribozyme",
        reference_sequence=sequence,
        raw_length=len(sequence),
        replaced_characters=0,
    )


@pytest.fixture
def assay_frame() -> pd.DataFrame:
    """A synthetic assay table covering single, double, and invalid mutants."""
    return pd.DataFrame(
        {
            "mutant": ["A1G", "C2A", "A1G,C2A", "A1U", "Z9Q", "A2G"],
            "DMS_score": [0.9, 0.5, 0.1, 0.7, 0.3, 0.2],
        }
    )


class FakeVariantMaskedScorer:
    """A per-position masked scorer that records the contexts it was asked to score.

    The returned log probability encodes both the base and the masked offset, so a test can
    assert that the protocol masked the intended position of the intended background
    without asserting on any model's numbers.
    """

    def __init__(self, nucleotide_limit: int = 1022) -> None:
        self._limit = nucleotide_limit
        self.contexts: list[tuple[str, int]] = []
        self.batches: list[int] = []

    @property
    def nucleotide_limit(self) -> int:
        """Nucleotide budget."""
        return self._limit

    def masked_site_log_probs_batch(self, contexts, offsets, bases):  # noqa: ANN001, ANN201
        """Return one per-base mapping per context."""
        self.batches.append(len(contexts))
        self.contexts.extend(zip(contexts, offsets, strict=True))
        return [{base: -(index + 1) - offset / 1000.0 for index, base in enumerate(bases)} for offset in offsets]


@pytest.fixture
def fake_variant_masked() -> FakeVariantMaskedScorer:
    """A per-position masked scorer fake."""
    return FakeVariantMaskedScorer()
