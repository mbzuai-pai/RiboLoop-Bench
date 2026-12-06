"""Real-weight checks, quarantined behind the gpu marker.

These load actual checkpoints and are skipped unless the snapshot environment variables are
set, so the default suite stays fast and offline.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from riboloop_bench.models import build_adapter
from riboloop_bench.rnagym.assays import AssayReference
from riboloop_bench.rnagym.config import load_models
from riboloop_bench.rnagym.scoring import prepare_masked_jobs

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

SEQUENCE = "GGCUAGCUAGGUCAGUAGCUUAGCAUCGAUCGAUCGAUUAGCUAGCUAGCUAGCUAGCAUCG"


def _reference() -> AssayReference:
    return AssayReference(
        dms_id="probe",
        rna_type="Ribozyme",
        reference_sequence=SEQUENCE,
        raw_length=len(SEQUENCE),
        replaced_characters=0,
    )


@pytest.mark.parametrize("alias", ["Riboloop-10M-Base", "Riboloop-100M-Base", "RNA-FM"])
def test_masked_adapter_scores_a_real_variant(alias: str) -> None:
    """A loadable masked model returns a finite log-ratio for a valid substitution."""
    import math

    registry = load_models(Path(__file__).resolve().parents[2] / "configs/rnagym/models.yaml")
    spec = registry.get(alias)
    if spec.path_env and not os.environ.get(spec.path_env):
        pytest.skip(f"{spec.path_env} is not set")

    adapter = build_adapter(spec)
    try:
        jobs, unparsed, outside = prepare_masked_jobs(_reference(), ["G1A"], spec.nucleotide_limit)
        assert not unparsed and not outside
        scores = adapter.score_masked_batch(jobs)
        assert len(scores) == 1
        assert math.isfinite(scores[0])
        metadata = adapter.safe_metadata()
        assert metadata["frozen"] is True
        assert "/" not in str(metadata), "adapter provenance must not carry a path"
    finally:
        adapter.close()
