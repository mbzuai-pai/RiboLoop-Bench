"""End-to-end CPU run of one unit through the patched upstream train/test scripts.

Uses a temporary copy of the upstream ``src/`` and the short PDB-RNA sequences with random
embeddings, trains for one epoch and scores the predictions. It checks wiring, not accuracy.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from riboloop_bench.folding.summarize import score_predictions
from riboloop_bench.folding.units import run_unit


@pytest.mark.slow
@pytest.mark.upstream
def test_pdb_rna_unit_on_cpu(folding_upstream: Path, tmp_path: Path) -> None:
    root = tmp_path / "upstream"
    shutil.copytree(folding_upstream / "src", root / "src")
    (root / "data" / "embeddings").mkdir(parents=True)
    data = pd.read_csv(folding_upstream / "data" / "PDB-RNA.csv")
    splits = pd.read_csv(folding_upstream / "data" / "PDB-RNA_splits.csv")
    data = data[data.sequence.str.len() <= 40]
    splits = splits[splits.id.isin(data.id)]
    assert set(splits.partition) == {"train", "test"}
    data.to_csv(root / "data" / "PDB-RNA.csv", index=False)
    splits.to_csv(root / "data" / "PDB-RNA_splits.csv", index=False)
    (root / "data" / "ArchiveII.csv").write_text("id,sequence,base_pairs,len\n")

    rng = np.random.default_rng(0)
    with h5py.File(root / "data" / "embeddings" / "Random_PDB-RNA.h5", "w") as output:
        for row in data.itertuples():
            output.create_dataset(row.id, data=rng.standard_normal((len(row.sequence), 8)).astype(np.float32))

    unit = run_unit("Random", "pdb-rna", None, tmp_path / "runs", epochs=1, require_gpu=False, upstream=root)

    assert (unit / "weights.pmt").is_file()
    metrics = pd.read_csv(unit / "metrics.csv")
    assert len(metrics) == 1
    log = (unit / "log.txt").read_text()
    assert "Random seed: 42" in log
    scored = score_predictions(unit / "partitions/test.csv", unit / "preds_test.csv", "Random", "PDB-RNA")
    assert len(scored) == (splits.partition == "test").sum()
    assert scored.F1.between(0, 1).all()
