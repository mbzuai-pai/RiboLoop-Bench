"""`evaluate`: one carded model scored on the RNA-type table under the protocol's rules, with no suite or shards."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pytest
import yaml

from riboloop_bench.models import get_card, load_model
from riboloop_bench.rnatype import cli
from riboloop_bench.rnatype.config import ModelProtocol, load_suite
from riboloop_bench.rnatype.data import rfam_mapping, write_rfam_mapping
from riboloop_bench.rnatype.model import AdapterEncoder
from riboloop_bench.rnatype.rna_type import analyze_rna_type_model, extract_rna_type_shard, merge_rna_type_model

TYPES = {"mRNA": (8, 50), "tRNA": (8, 20), "lncRNA": (4, 45), "miRNA": (4, 22)}
"""RNA type: (rows, length). mRNA and lncRNA exceed the card's 30-nt limit and are long (> 40 nt)."""
RFAM = {"tRNA": "RF00005", "miRNA": "RF00027"}
COUNTS = {"overall": 24, "functional": 24, "regulatory": 8, "long": 12, "rfam": 12}


def _identity(path: Path, relative_path: str, **extra: Any) -> dict[str, Any]:
    data = path.read_bytes()
    return {"relative_path": relative_path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **extra}


def test_evaluate_matches_the_sharded_campaign_for_one_card(
    repo_root: Path,
    tiny_model: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rng = random.Random(0)
    rows, hits = [], []
    for rna_type, (count, length) in TYPES.items():
        for _ in range(count):
            seq_id = f"URS{len(rows):010d}"
            rows.append(f"{seq_id}\t{rna_type}\t{''.join(rng.choices('ACGU', k=length))}\t{length}\tfalse")
            if rna_type in RFAM:
                hits.append("\t".join([seq_id, RFAM[rna_type], "50.0", "1e-10", "", "", "", "", rna_type]))
    document = yaml.safe_load((repo_root / "configs/rnatype/protocol.yaml").read_text())
    data = document["data"]
    table = tmp_path / "vendor/RIBOSPAN-FM" / data["rna_type_sequences"]["relative_path"]
    table.parent.mkdir(parents=True)
    table.write_text("id\trna_type\tsequence\tlength\tstore_truncated\n" + "\n".join(rows) + "\n", encoding="utf-8")
    rfam = tmp_path / "rfam_annotations.tsv.gz"
    with gzip.open(rfam, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(hits) + "\n")
    data["rna_type_sequences"] = _identity(table, data["rna_type_sequences"]["relative_path"], rows=len(rows))
    data["rfam_annotations"] = _identity(rfam, data["rfam_annotations"]["relative_path"])
    document["rna_type"].update(
        knn_k=3, min_type_count=4, long_original_length_gt=40, rfam_top_k=2, expected_counts=COUNTS
    )
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text(yaml.safe_dump(document), encoding="utf-8")
    cards = tmp_path / "models.yaml"
    card = {"alias": "tiny", "family": "masked_lm", "source": "tiny-rna-lm", "nucleotide_limit": 30}
    cards.write_text(yaml.safe_dump({"models": [card]}), encoding="utf-8")

    output = tmp_path / "out"
    model = ["--model", "tiny", "--models-file", str(cards), "--model-path", str(tiny_model)]
    files = ["--protocol", str(protocol), "--upstream", str(tmp_path / "vendor/RIBOSPAN-FM")]
    files += ["--rfam-annotations", str(rfam), "--output-dir", str(output)]
    assert cli.main(["evaluate", *model, *files, "--max-batch-tokens", "64"]) == 0

    metrics = json.loads((output / "rna_type/tiny/metrics.json").read_text())
    assert {space: value["n_sequences"] for space, value in metrics["metrics"].items()} == COUNTS
    assert (metrics["model"], metrics["inference_k"], metrics["suite_sha256"]) == ("tiny", 0, None)
    printed = json.loads(capsys.readouterr().out)
    assert printed["rfam"] == {
        "accuracy": metrics["metrics"]["rfam"]["accuracy"],
        "purity": metrics["metrics"]["rfam"]["purity_mean"],
    }
    assert (output / "rna_type/tiny/metrics.csv").is_file()
    measured = json.loads((output / "rna_type/paper_table.json").read_text())["rows"][-1]
    assert (measured["model"], measured["source"]) == ("tiny", "measured")

    # The campaign path (two shards, merge, score) gives the same metrics for the same card.
    suite = tmp_path / "suite.yaml"
    budgets = {"Riboloop-10M-Base": 1024, "Riboloop-100M-Base": 1024, "tiny": 64}
    rna_type = {"enabled": True, "rows": 24, "shards_per_model": 2, "batch_token_budget": budgets, "max_batch_size": 4}
    long_context = {"enabled": False, "shards_per_model": 1, "profile": "smoke"}
    resources = {"group_size": 1, "expected_units": 4, "expected_groups": 4}
    suite_document = {"schema_version": 1, "protocol": "protocol.yaml", "suite": "tiny", "rna_type": rna_type}
    suite.write_text(yaml.safe_dump({**suite_document, "long_context": long_context, "resources": resources}))
    loaded = load_suite(suite)
    tiny = ModelProtocol("tiny", get_card("tiny", cards), hidden_size=16)
    encoder = AdapterEncoder(load_model(tiny.card, path=tiny_model), tiny)
    campaign = tmp_path / "campaign"
    for shard in (0, 1):
        extract_rna_type_shard(
            loaded, model=tiny, shard_index=shard, dataset_path=table, output_root=campaign, encoder=encoder
        )
    embeddings, records = merge_rna_type_model(loaded, model=tiny, dataset_path=table, output_root=campaign)
    mapping = rfam_mapping(records, rfam)
    analyze_rna_type_model(
        loaded.protocol, model=tiny, records=records, embeddings=embeddings, rfam=mapping, output_root=campaign
    )
    assert json.loads((campaign / "rna_type/tiny/metrics.json").read_text())["metrics"] == metrics["metrics"]
    # `evaluate` writes the Rfam mapping that Beta's --rfam-mapping reads, byte for byte as `aggregate` does.
    aggregated = write_rfam_mapping(records, mapping, campaign / "rna_type/rfam_mapping.csv")
    assert (output / "rna_type/rfam_mapping.csv").read_bytes() == aggregated.read_bytes()
    assert sum(hit is not None for hit in mapping) == 12
