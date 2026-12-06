"""The released RIBOSPAN tables: reading them and their Rfam labels."""

from __future__ import annotations

import csv
import gzip
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from riboloop_bench.common.io import write_csv

DNA_ALPHABET = frozenset("ACGTN")


@dataclass(frozen=True)
class SequenceRecord:
    """One row from the released RNA-type test table."""

    index: int
    seq_id: str
    rna_type: str
    sequence: str
    original_length: int
    store_truncated: bool
    header: str


@dataclass(frozen=True)
class RfamHit:
    """Best released RNAcentral Rfam hit for one sequence."""

    seq_id: str
    rfam_id: str
    score: float | None
    evalue: float
    rfam_description: str


def normalize_sequence(sequence: str) -> str:
    """Normalize U to T and unsupported symbols to N."""

    normalized = str(sequence).strip().upper().replace("U", "T")
    if not normalized:
        raise ValueError("empty RNA sequence")
    return "".join(base if base in DNA_ALPHABET else "N" for base in normalized)


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes"}


def load_rna_type_records(path: str | Path, *, expected_rows: int | None = None) -> list[SequenceRecord]:
    """Read the released 90,000-row RNA-type table without reordering."""

    records: list[SequenceRecord] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"id", "rna_type", "sequence", "length", "store_truncated"}
        if reader.fieldnames is None or required - set(reader.fieldnames):
            raise ValueError(f"RNA-type TSV is missing fields: {sorted(required - set(reader.fieldnames or []))}")
        for index, row in enumerate(reader):
            seq_id = str(row.get("id") or "").strip()
            rna_type = str(row.get("rna_type") or "").strip() or "UNK"
            sequence = normalize_sequence(str(row.get("sequence") or ""))
            if not seq_id:
                raise ValueError(f"RNA-type row {index + 2} has an empty id")
            original_length = int(str(row.get("length") or len(sequence)))
            if original_length < len(sequence):
                raise ValueError(f"RNA-type row {index + 2} original length is shorter than stored sequence")
            records.append(
                SequenceRecord(
                    index=index,
                    seq_id=seq_id,
                    rna_type=rna_type,
                    sequence=sequence,
                    original_length=original_length,
                    store_truncated=_truthy(row.get("store_truncated")),
                    header=str(row.get("header") or seq_id),
                )
            )
    if expected_rows is not None and len(records) != expected_rows:
        raise ValueError(f"RNA-type row count mismatch: {len(records)} != {expected_rows}")
    return records


def _parse_evalue(raw: str) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float("inf")


def stream_best_rfam_hits(path: str | Path, keep_ids: set[str]) -> dict[str, RfamHit]:
    """Match upstream's lowest-E-value, higher-score tie-break rule."""

    best: dict[str, RfamHit] = {}
    with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[0] not in keep_ids:
                continue
            hit = RfamHit(
                seq_id=parts[0],
                rfam_id=parts[1],
                score=float(parts[2]) if parts[2] else None,
                evalue=_parse_evalue(parts[3]),
                rfam_description=parts[8],
            )
            previous = best.get(hit.seq_id)
            if previous is None:
                best[hit.seq_id] = hit
                continue
            previous_score = previous.score if previous.score is not None else float("-inf")
            current_score = hit.score if hit.score is not None else float("-inf")
            if (hit.evalue, -current_score) < (previous.evalue, -previous_score):
                best[hit.seq_id] = hit
    return best


def rfam_mapping(records: Sequence[SequenceRecord], annotations_path: str | Path) -> list[RfamHit | None]:
    """Return one optional best Rfam hit per released sequence row."""

    keep_ids = {record.seq_id for record in records if record.seq_id.startswith("URS")}
    best = stream_best_rfam_hits(annotations_path, keep_ids)
    return [best.get(record.seq_id) for record in records]


def _rfam_sort_key(rfam_id: str) -> tuple[int, str]:
    digits = "".join(character for character in rfam_id if character.isdigit())
    return (int(digits) if digits else 10**9, rfam_id)


def top_rfam_mask(mapping: Sequence[RfamHit | None], top_k: int = 20) -> tuple[list[bool], list[str]]:
    """Match upstream top-family selection and deterministic tie ordering."""

    labels = [hit.rfam_id for hit in mapping if hit is not None]
    counts = Counter(labels)
    selected = {
        family for family, _ in sorted(counts.items(), key=lambda item: (-item[1], _rfam_sort_key(item[0])))[:top_k]
    }
    mask = [hit is not None and hit.rfam_id in selected for hit in mapping]
    order = sorted(selected, key=_rfam_sort_key)
    return mask, order


def write_rfam_mapping(
    records: Sequence[SequenceRecord],
    mapping: Sequence[RfamHit | None],
    destination: str | Path,
) -> Path:
    """Write an upstream-compatible sequence-to-Rfam CSV."""
    if len(records) != len(mapping):
        raise ValueError("Rfam mapping length does not match records")
    rows = [
        {
            "seq_id": record.seq_id,
            "rna_type": record.rna_type,
            "length": record.original_length,
            "has_urs": record.seq_id.startswith("URS"),
            "has_rfam": hit is not None,
            "rfam_id": "" if hit is None else hit.rfam_id,
            "rfam_description": "" if hit is None else hit.rfam_description,
            "score": "" if hit is None or hit.score is None else hit.score,
            "evalue": "" if hit is None else hit.evalue,
        }
        for record, hit in zip(records, mapping, strict=True)
    ]
    fields = ["seq_id", "rna_type", "length", "has_urs", "has_rfam", "rfam_id", "rfam_description", "score", "evalue"]
    return write_csv(destination, rows, fields)
