"""A whole campaign through the command line, on a two-assay protocol and a fake model."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

from riboloop_bench.rnagym import cli, provenance, worker
from riboloop_bench.rnagym.collection import CollectionError
from riboloop_bench.rnagym.metrics import METRICS, RNA_TYPES


class FakeAdapter:
    """Scores a masked variant by its sites and window, deterministically."""

    def __init__(self, spec) -> None:  # noqa: ANN001
        self.nucleotide_limit = spec.nucleotide_limit

    def score_masked_batch(self, jobs):  # noqa: ANN001, ANN201
        return [len(job.sites) + job.sites[0].window_position / 10.0 for job in jobs]

    def safe_metadata(self) -> dict[str, object]:
        return {"frozen": True}

    def close(self) -> None:
        pass


@pytest.fixture
def campaign(tmp_path: Path, configs: Path) -> dict[str, Path]:
    """An RNAGym checkout with a pinned two-assay reference sheet, its protocol, a suite and staged assays."""
    sheet = tmp_path / "RNAGym" / "fitness" / "reference_sheet_final.csv"
    sheet.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "DMS_ID": ["One_ribozyme", "Two_tRNA"],
            "RNA_TYPE": ["Ribozyme", "tRNA"],
            "RAW_CONSTRUCT_SEQ": ["ACGUACGUAC", "GGCAUUCAGC"],
        }
    ).to_csv(sheet, index=False)
    protocol = {
        "schema_version": 1,
        "upstream": {"repository": "https://example.invalid/RNAGym", "commit": "0" * 40},
        "data": {
            "reference_sheet": {
                "relative_path": "fitness/reference_sheet_final.csv",
                "rows": 2,
                "bytes": sheet.stat().st_size,
                "sha256": hashlib.sha256(sheet.read_bytes()).hexdigest(),
            }
        },
        "benchmark": {"expected_assays": 2, "rna_types": list(RNA_TYPES), "metrics": list(METRICS)},
    }
    suite = {
        "schema_version": 1,
        "suite": "tiny",
        "protocol": str(tmp_path / "protocol.yaml"),
        "models": str((configs / "models.yaml").resolve()),
        "model_aliases": ["RNA-FM", "Riboloop-10M-Base"],
        "resources": {"expected_units": 2},
    }
    (tmp_path / "protocol.yaml").write_text(yaml.safe_dump(protocol), encoding="utf-8")
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite), encoding="utf-8")
    assays = tmp_path / "assays"
    assays.mkdir()
    variants = {"One_ribozyme": ["A1G", "C2U", "G3A,U4C", "A5C", "C6G"], "Two_tRNA": ["G1A", "G2U", "C3A,A4G", "U5C"]}
    for dms_id, mutants in variants.items():
        frame = pd.DataFrame({"mutant": mutants, "DMS_score": [0.1 * index for index in range(len(mutants))]})
        frame.to_csv(assays / f"{dms_id}.csv", index=False)
    return {"upstream": tmp_path / "RNAGym", "protocol": tmp_path / "protocol.yaml", "suite": tmp_path / "suite.yaml"}


def test_prepare_manifest_run_aggregate(
    campaign: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "build_adapter", lambda spec, device=None: FakeAdapter(spec))
    upstream = ["--upstream", str(campaign["upstream"])]
    lock = str(tmp_path / "lock.json")
    prepare = ["prepare", "--protocol", str(campaign["protocol"]), "--assays-dir", str(tmp_path / "assays")]
    assert cli.main([*prepare, *upstream, "--lock", lock]) == 0
    assert json.loads(Path(lock).read_text())["present_assays"] == 2
    assert cli.main([*prepare, *upstream, "--lock", lock, "--verify"]) == 0

    manifest, plan = str(tmp_path / "units.jsonl"), str(tmp_path / "plan.json")
    assert cli.main(["manifest", "--suite", str(campaign["suite"]), "--output", manifest, "--plan", plan]) == 0
    campaign_args = [
        "--suite",
        str(campaign["suite"]),
        "--manifest",
        manifest,
        "--assays-dir",
        str(tmp_path / "assays"),
    ]
    output = tmp_path / "out"
    campaign_args += ["--run-dir", str(output), *upstream]
    assert cli.main(["run", *campaign_args, "--index", "1"]) == 0
    assert not (output / "predictions" / "RNA-FM").exists(), "--index runs that unit only"
    with pytest.raises(CollectionError, match="no state file"):
        cli.main(["aggregate", *campaign_args, "--output-dir", str(tmp_path / "tables")])
    partial = tmp_path / "partial"
    assert cli.main(["aggregate", *campaign_args, "--output-dir", str(partial), "--allow-partial"]) == 0
    assert json.loads((partial / "summary.json").read_text())["provenance"]["models"] == ["Riboloop-10M-Base"]

    assert cli.main(["run", *campaign_args]) == 0
    tables = tmp_path / "tables"
    assert cli.main(["aggregate", *campaign_args, "--output-dir", str(tables)]) == 0
    predictions = pd.read_csv(output / "predictions" / "Riboloop-10M-Base" / "One_ribozyme.csv")
    assert list(predictions.columns) == ["mutant", "DMS_score", "Riboloop-10M-Base_score"]
    assert "**Riboloop-10M-Base**" in (tables / "leaderboard.md").read_text()
    summary = json.loads((tables / "summary.json").read_text())
    assert summary["coverage"]["complete"] is True
    assert summary["provenance"]["models"] == ["RNA-FM", "Riboloop-10M-Base"]

    monkeypatch.setattr(provenance, "environment_report", lambda: {"accelerator_available": False})
    assert cli.main(["run", *campaign_args, "--index", "0", "--require-single-gpu"]) == 1  # no GPU: the unit fails
    first = json.loads(Path(manifest).read_text().splitlines()[0])["unit_id"]
    assert json.loads((output / "units" / first / "state.json").read_text())["state"] == "complete"  # untouched


def test_prepare_downloads_a_verified_archive_and_flattens_its_folder(
    campaign: dict[str, Path], tmp_path: Path
) -> None:
    """The archive keeps the tables in ``assays/``; a corrupt local copy is fetched again, a wrong one never lands."""
    source = tmp_path / "published.zip"
    with zipfile.ZipFile(source, "w") as bundle:
        for table in sorted((tmp_path / "assays").iterdir()):
            bundle.write(table, f"assays/{table.name}")
    protocol = yaml.safe_load(campaign["protocol"].read_text())
    protocol["distribution"] = {
        "processed_assays": {
            "relative_path": "published.zip",
            "bytes": source.stat().st_size,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "download_url": source.as_uri(),
        }
    }
    campaign["protocol"].write_text(yaml.safe_dump(protocol), encoding="utf-8")
    archive, staged, lock = tmp_path / "download" / "archive.zip", tmp_path / "staged", tmp_path / "lock.json"
    archive.parent.mkdir()
    archive.write_bytes(source.read_bytes()[:100])  # an interrupted earlier download
    prepare = ["prepare", "--protocol", str(campaign["protocol"]), "--upstream", str(campaign["upstream"])]
    prepare += ["--assays-dir", str(staged), "--lock", str(lock), "--archive", str(archive)]

    assert cli.main(prepare) == 0
    assert archive.read_bytes() == source.read_bytes()
    assert sorted(path.name for path in staged.iterdir()) == ["One_ribozyme.csv", "Two_tRNA.csv"]
    assert json.loads(lock.read_text())["present_assays"] == 2

    protocol["distribution"]["processed_assays"]["sha256"] = "0" * 64
    campaign["protocol"].write_text(yaml.safe_dump(protocol), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere" / "archive.zip"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cli.main([*prepare[:-1], str(elsewhere)])
    assert list(elsewhere.parent.iterdir()) == []
