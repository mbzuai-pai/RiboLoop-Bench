"""RNAGym assay inputs: the reference sheet, per-assay variant tables, and mutant parsing.

Every normalization rule here reproduces the pinned RNAGym scorer
(`fitness/baselines/RNA_FM/compute_fitness.py`, masked-marginals branch), because a
zero-shot score is only comparable with a published RNAGym row if the wild-type string
and the mutant strings were derived the same way.

Two rules are easy to miss and are load-bearing:

- the wild type comes from ``RAW_CONSTRUCT_SEQ`` only, uppercased with a literal ``T``
  to ``U`` substitution, after which every non-AUCG character becomes ``N``. The assay
  table's own ``sequence`` column is never consulted on the masked-marginals path;
- a mutant string is normalized with ``upper``, ``T`` to ``U``, then ``N`` to ``-``. The
  second substitution rewrites ``A5N`` into ``A5-`` and therefore scores the gap token,
  not the ambiguity token.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REFERENCE_COLUMNS = ("DMS_ID", "RNA_TYPE", "RAW_CONSTRUCT_SEQ")
"""Reference-sheet columns the zero-shot protocol consumes."""

NUCLEOTIDES = frozenset("AUCG")
MUTANT_COLUMN = "mutant"
ASSAY_SCORE_COLUMN = "DMS_score"
SEQUENCE_COLUMN = "sequence"


class AssayError(ValueError):
    """Raised when an assay input violates the RNAGym contract."""


@dataclass(frozen=True)
class MutationSite:
    """One substitution, resolved against the cleaned reference sequence."""

    position: int
    """Zero-based position in the full reference sequence."""

    wild_type: str
    mutant: str


@dataclass(frozen=True)
class AssayReference:
    """One row of the RNAGym reference sheet."""

    dms_id: str
    rna_type: str
    reference_sequence: str
    """Cleaned wild type: uppercase, ``T`` to ``U``, non-AUCG replaced with ``N``."""

    raw_length: int
    replaced_characters: int
    """Count of reference characters that :func:`clean_sequence` rewrote to ``N``."""

    @property
    def length(self) -> int:
        """Reference length in nucleotides."""
        return len(self.reference_sequence)


@dataclass(frozen=True)
class SequenceWindow:
    """A contiguous slice of the reference sequence submitted to a model."""

    sequence: str
    start: int
    windowed: bool


def clean_sequence(sequence: str) -> tuple[str, int]:
    """Apply the upstream wild-type cleaning rule.

    Args:
        sequence: Raw ``RAW_CONSTRUCT_SEQ`` value.

    Returns:
        The cleaned sequence and the number of characters replaced by ``N``.
    """
    folded = sequence.strip().upper().replace("T", "U")
    cleaned = "".join(character if character in NUCLEOTIDES else "N" for character in folded)
    replaced = sum(1 for character in folded if character not in NUCLEOTIDES)
    return cleaned, replaced


def normalize_mutant(value: object) -> str:
    """Apply the upstream masked-marginals mutant normalization."""
    return str(value).upper().replace("T", "U").replace("N", "-").strip()


def load_reference_sheet(path: str | Path, *, expected_rows: int | None = None) -> list[AssayReference]:
    """Load and clean the RNAGym reference sheet.

    Accepts the repository CSV (which carries a UTF-8 BOM) and the Hugging Face parquet
    distribution (which uses lowercase column names); column names are folded to the
    uppercase form the upstream scorer expects.

    Args:
        path: Reference sheet path, ``.csv`` or ``.parquet``.
        expected_rows: When given, the row count must match exactly.

    Raises:
        AssayError: On a missing column, an unexpected row count, a duplicate assay id,
            or an empty reference sequence.
    """
    location = Path(path)
    # The repository CSV carries a UTF-8 BOM, which would otherwise become part of the
    # first column's name and hide the DMS_ID column.
    frame = pd.read_parquet(location) if location.suffix == ".parquet" else pd.read_csv(location, encoding="utf-8-sig")
    frame.columns = [str(column).strip().upper() for column in frame.columns]

    missing = [column for column in REFERENCE_COLUMNS if column not in frame.columns]
    if missing:
        raise AssayError(f"reference sheet {location.name} is missing columns: {missing}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise AssayError(f"reference sheet has {len(frame)} rows, expected {expected_rows}")

    references: list[AssayReference] = []
    seen: set[str] = set()
    for _, row in frame.iterrows():
        dms_id = str(row["DMS_ID"]).strip()
        if dms_id in seen:
            raise AssayError(f"duplicate DMS_ID in reference sheet: {dms_id}")
        seen.add(dms_id)
        raw = str(row["RAW_CONSTRUCT_SEQ"])
        cleaned, replaced = clean_sequence(raw)
        if not cleaned:
            raise AssayError(f"empty reference sequence for {dms_id}")
        references.append(
            AssayReference(
                dms_id=dms_id,
                rna_type=str(row["RNA_TYPE"]).strip(),
                reference_sequence=cleaned,
                raw_length=len(raw.strip()),
                replaced_characters=replaced,
            )
        )
    return references


def assay_table_path(assays_dir: str | Path, dms_id: str) -> Path | None:
    """The staged variant table of one assay, ``<DMS_ID>.csv`` or else ``.parquet``, if present."""
    for suffix in (".csv", ".parquet"):
        path = Path(assays_dir) / f"{dms_id}{suffix}"
        if path.is_file():
            return path
    return None


def load_assay_table(path: str | Path) -> pd.DataFrame:
    """Load one per-assay variant table.

    The returned frame keeps every upstream column and adds a normalized
    ``mutant_normalized`` column. Rows with a missing ``mutant`` are dropped, matching
    upstream, so the wild-type row never reaches the scorer.

    Raises:
        AssayError: When the required columns are absent.
    """
    location = Path(path)
    frame = pd.read_parquet(location) if location.suffix == ".parquet" else pd.read_csv(location)
    renamed = {column: str(column) for column in frame.columns}
    frame = frame.rename(columns=renamed)
    lowered = {str(column).lower(): str(column) for column in frame.columns}
    for canonical in (MUTANT_COLUMN, ASSAY_SCORE_COLUMN):
        if canonical not in frame.columns:
            source = lowered.get(canonical.lower())
            if source is None:
                raise AssayError(f"assay table {location.name} is missing the '{canonical}' column")
            frame = frame.rename(columns={source: canonical})
    frame = frame[~frame[MUTANT_COLUMN].isna()].copy()
    frame[MUTANT_COLUMN] = frame[MUTANT_COLUMN].map(normalize_mutant)
    return frame.reset_index(drop=True)


def parse_mutant(mutant: str, reference: str) -> tuple[MutationSite, ...] | None:
    """Parse a normalized mutant string against the cleaned reference sequence.

    Mutation positions are one-based, as upstream hard-codes.

    Args:
        mutant: Normalized comma-separated mutant string, for example ``"A5G,C7U"``.
        reference: Cleaned reference sequence.

    Returns:
        The parsed sites, or ``None`` when the string is malformed, a position falls
        outside the reference, or a stated wild-type base disagrees with the reference.
        Upstream records such a row as ``NaN`` rather than dropping it, so returning
        ``None`` here is what produces that ``NaN``.
    """
    tokens = [token.strip() for token in mutant.split(",") if token.strip()]
    if not tokens:
        return None
    sites: list[MutationSite] = []
    for token in tokens:
        if len(token) < 3:
            return None
        wild_type, mutant_base, digits = token[0], token[-1], token[1:-1]
        if not digits.isdigit():
            return None
        position = int(digits) - 1
        if position < 0 or position >= len(reference):
            return None
        if reference[position] != wild_type:
            return None
        sites.append(MutationSite(position=position, wild_type=wild_type, mutant=mutant_base))
    return tuple(sites)


def window_for(reference: str, sites: Sequence[MutationSite], nucleotide_limit: int) -> SequenceWindow | None:
    """Select the model input window for one variant, reproducing upstream's rule.

    A sequence that fits the model's nucleotide budget is submitted whole. A longer
    sequence is cut to a window of exactly ``nucleotide_limit`` nucleotides centred on
    the midpoint of the variant's mutated positions and clamped to the 3' end, which is
    what keeps every window in an assay the same length and therefore batchable.

    Args:
        reference: Cleaned reference sequence.
        sites: Parsed mutation sites of one variant.
        nucleotide_limit: Model nucleotide budget, excluding boundary tokens.

    Returns:
        The window, or ``None`` when a mutated position falls outside it.
    """
    if nucleotide_limit < 1:
        raise AssayError(f"nucleotide_limit must be positive, got {nucleotide_limit}")
    if not sites:
        return None
    if len(reference) <= nucleotide_limit:
        return SequenceWindow(sequence=reference, start=0, windowed=False)

    positions = [site.position for site in sites]
    centre = (min(positions) + max(positions)) // 2
    start = max(0, centre - nucleotide_limit // 2)
    stop = min(len(reference), start + nucleotide_limit)
    if stop == len(reference):
        start = max(0, len(reference) - nucleotide_limit)
    window = reference[start:stop]
    if not all(start <= position < start + len(window) for position in positions):
        return None
    return SequenceWindow(sequence=window, start=start, windowed=True)


def summarize_references(references: Iterable[AssayReference]) -> dict[str, object]:
    """Summarize a reference sheet for provenance records."""
    items = list(references)
    lengths = [reference.length for reference in items]
    types: dict[str, int] = {}
    for reference in items:
        types[reference.rna_type] = types.get(reference.rna_type, 0) + 1
    return {
        "assays": len(items),
        "rna_types": dict(sorted(types.items())),
        "length_min": min(lengths) if lengths else 0,
        "length_max": max(lengths) if lengths else 0,
        "replaced_characters": sum(reference.replaced_characters for reference in items),
    }
