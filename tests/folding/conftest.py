"""Fixtures for the RNA-LLM Folding tests.

Tests that need the fetched upstream checkout (``riboloop-bench folding fetch``) are marked
``upstream`` and use :func:`folding_upstream`, which skips when the checkout is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.folding.upstream import UpstreamNotFoundError, require_upstream


@pytest.fixture
def folding_upstream() -> Path:
    """Return the fetched upstream checkout, or skip."""
    try:
        return require_upstream()
    except UpstreamNotFoundError as error:
        pytest.skip(str(error))


@pytest.fixture
def fake_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a minimal stand-in for the upstream layout with tiny PDB-RNA data.

    The scripts are placeholders: tests using this fixture never execute them.
    """
    root = tmp_path / "upstream"
    (root / "src").mkdir(parents=True)
    (root / "data" / "embeddings").mkdir(parents=True)
    (root / "src" / "train_model.py").write_text("")
    (root / "src" / "test_model.py").write_text("")
    (root / "data" / "ArchiveII.csv").write_text("id,sequence,base_pairs,len\n")
    (root / "data" / "PDB-RNA.csv").write_text(
        "id,sequence,base_pairs,len\n"
        'r1,GGGAAACCC,"[[1, 9], [2, 8], [3, 7]]",9\n'
        'r2,GCAUAGC,"[[1, 7]]",7\n'
        'r3,AAAA,"[]",4\n'
    )
    (root / "data" / "PDB-RNA_splits.csv").write_text("id,partition\nr1,train\nr2,train\nr3,test\n")
    monkeypatch.setenv("RIBOLOOP_FOLDING_UPSTREAM", str(root))
    return root
