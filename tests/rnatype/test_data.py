"""Released data semantics and Rfam ordering."""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.common.config import FileIdentity
from riboloop_bench.common.download import materialize_file
from riboloop_bench.common.provenance import sha256_file
from riboloop_bench.rnatype.config import load_protocol
from riboloop_bench.rnatype.data import (
    RfamHit,
    load_rna_type_records,
    normalize_sequence,
    top_rfam_mask,
)
from riboloop_bench.rnatype.metrics import label_space_indices


def test_normalize_sequence() -> None:
    assert normalize_sequence("augx-") == "ATGNN"


def test_materialize_downloads_verifies_and_leaves_nothing_on_a_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source.tsv.gz"
    source.write_bytes(b"released object")
    identity = FileIdentity("data/x.tsv.gz", source.stat().st_size, sha256_file(source), download_url=source.as_uri())
    target = materialize_file(identity, tmp_path / "out" / "x.tsv.gz")
    assert target.read_bytes() == b"released object"
    wrong = FileIdentity("data/x.tsv.gz", identity.bytes, "0" * 64, download_url=source.as_uri())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        materialize_file(wrong, tmp_path / "bad" / "x.tsv.gz")
    assert list((tmp_path / "bad").iterdir()) == []


def test_rfam_top_k_uses_count_then_numeric_id() -> None:
    mapping = [
        RfamHit("a", "RF00010", 1.0, 0.0, "a"),
        RfamHit("b", "RF00002", 1.0, 0.0, "b"),
        RfamHit("c", "RF00010", 1.0, 0.0, "a"),
        RfamHit("d", "RF00002", 1.0, 0.0, "b"),
        RfamHit("e", "RF00001", 1.0, 0.0, "c"),
        None,
    ]
    mask, order = top_rfam_mask(mapping, top_k=2)
    assert mask == [True, True, True, True, False, False]
    assert order == ["RF00002", "RF00010"]


@pytest.mark.upstream
def test_released_rna_type_counts(repo_root: Path, ribospan_root: Path) -> None:
    protocol = load_protocol(repo_root / "configs/rnatype/protocol.yaml")
    identity = protocol.data["rna_type_sequences"]
    path = ribospan_root / identity.relative_path
    records = load_rna_type_records(path, expected_rows=90000)
    assert sum(record.original_length > 1024 for record in records) == 17156
    assert max(record.original_length for record in records) == 539016
    assert max(len(record.sequence) for record in records) == 10240
    assert len(label_space_indices(records, space="overall")[0]) == 89955
    assert len(label_space_indices(records, space="functional")[0]) == 60892
    assert len(label_space_indices(records, space="regulatory")[0]) == 29895
    assert len(label_space_indices(records, space="long")[0]) == 17130
