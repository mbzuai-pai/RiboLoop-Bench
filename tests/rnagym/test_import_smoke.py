"""Import and wiring checks."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.smoke


def test_package_imports() -> None:
    """Every module imports without torch installed."""
    import riboloop_bench.rnagym
    from riboloop_bench.rnagym import (
        assays,
        cli,
        collection,
        config,
        manifest,
        metrics,
        ncrna,
        pipeline,
        provenance,
        scoring,
        tables,
        throughput,
        worker,
    )

    assert riboloop_bench.rnagym.__version__
    modules = (assays, cli, collection, config, manifest, metrics, ncrna, pipeline, provenance, scoring, tables)
    for module in (*modules, throughput, worker):
        assert module.__doc__


def test_adapter_families_cover_both_modes() -> None:
    """Every declared family maps to one of the two protocol scoring modes."""
    from riboloop_bench.models import describe_families
    from riboloop_bench.rnagym.scoring import SCORING_MODES

    families = describe_families()
    assert families
    declared = {mode for modes in families.values() for mode in modes}
    assert declared <= set(SCORING_MODES)
    assert declared == set(SCORING_MODES), "every protocol must have at least one family that serves it"
