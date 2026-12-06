"""Collection across independent canonical Run outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from riboloop_bench.rnatype.collection import collect_runs, load_run_table
from riboloop_bench.rnatype.config import load_suite
from riboloop_bench.rnatype.manifest import generate_units


def test_collect_independent_run_outputs(repo_root: Path, tmp_path: Path) -> None:
    suite = load_suite(repo_root / "configs/rnatype/suites/smoke.yaml")
    units = generate_units(suite, pair_manifest_sha256="b" * 64)
    table_path = tmp_path / "runs.tsv"
    locations = []
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["unit_index", "unit_id", "run_id", "run_dir"],
            delimiter="\t",
        )
        writer.writeheader()
        for unit in units:
            run_dir = tmp_path / f"run-{unit.unit_index}"
            output = run_dir / "outputs"
            state = {
                **unit.to_dict(),
                "state": "complete",
            }
            state_path = output / "units" / unit.unit_id / "state.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state), encoding="utf-8")
            if unit.task == "rna_type":
                base = output / "embeddings" / unit.model_alias / "shards"
                stem = f"shard-{unit.shard_index:02d}-of-{unit.shard_count:02d}"
                base.mkdir(parents=True, exist_ok=True)
                (base / f"{stem}.npz").write_bytes(b"npz")
                (base / f"{stem}.json").write_text("{}", encoding="utf-8")
            else:
                base = output / "long_context" / unit.model_alias / "shards"
                stem = f"shard-{unit.shard_index:02d}-of-{unit.shard_count:02d}"
                base.mkdir(parents=True, exist_ok=True)
                (base / f"{stem}.jsonl").write_text("{}\n", encoding="utf-8")
                (base / f"{stem}.json").write_text("{}", encoding="utf-8")
            row = {
                "unit_index": unit.unit_index,
                "unit_id": unit.unit_id,
                "run_id": f"R-test-{unit.unit_index}",
                "run_dir": str(run_dir.resolve()),
            }
            writer.writerow(row)
            locations.append(row)
    loaded = load_run_table(table_path)
    destination = tmp_path / "analysis"
    report = collect_runs(units, loaded, destination)
    assert report["unit_count"] == 4
    assert report["files_collected"] == 12
    assert (destination / "collection.json").is_file()
