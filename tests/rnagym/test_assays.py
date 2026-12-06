"""Reference-sheet loading, mutant parsing, and windowing."""

from __future__ import annotations

from pathlib import Path

import pytest

from riboloop_bench.rnagym.assays import (
    AssayError,
    clean_sequence,
    load_reference_sheet,
    normalize_mutant,
    parse_mutant,
    window_for,
)
from riboloop_bench.rnagym.scoring import MutationSite


def test_clean_sequence_folds_thymine_and_masks_ambiguity() -> None:
    """T becomes U and every non-AUCG character becomes N."""
    cleaned, replaced = clean_sequence("acgt-nRy")
    assert cleaned == "ACGUNNNN"
    assert replaced == 4


def test_normalize_mutant_rewrites_n_as_gap() -> None:
    """The upstream normalization rewrites N to the gap symbol, not to N."""
    assert normalize_mutant(" a5t ") == "A5U"
    assert normalize_mutant("A5N") == "A5-"


def test_parse_mutant_accepts_valid_and_rejects_invalid() -> None:
    """A one-based position is resolved, and every failure mode returns None."""
    reference = "ACGUACGU"
    assert parse_mutant("A1G", reference) == (MutationSite(position=0, wild_type="A", mutant="G"),)
    assert len(parse_mutant("A1G,C2U", reference) or ()) == 2
    assert parse_mutant("C1G", reference) is None, "wild-type mismatch must not score"
    assert parse_mutant("A99G", reference) is None, "out-of-range position must not score"
    assert parse_mutant("A0G", reference) is None, "position zero is not a valid one-based index"
    assert parse_mutant("AxG", reference) is None
    assert parse_mutant("", reference) is None


def test_window_passes_short_sequences_through() -> None:
    """A sequence inside the budget is submitted whole and marked unwindowed."""
    reference = "ACGU" * 10
    sites = (MutationSite(position=5, wild_type=reference[5], mutant="A"),)
    window = window_for(reference, sites, 1022)
    assert window is not None
    assert window.sequence == reference
    assert window.start == 0
    assert window.windowed is False


def test_window_is_exactly_the_budget_and_contains_the_site() -> None:
    """A long sequence yields a budget-sized window that still holds the mutated site."""
    reference = "ACGU" * 500  # 2000 nt
    for position in (0, 700, 1300, 1999):
        sites = (MutationSite(position=position, wild_type=reference[position], mutant="A"),)
        window = window_for(reference, sites, 1022)
        assert window is not None, position
        assert len(window.sequence) == 1022
        assert window.windowed is True
        offset = position - window.start
        assert 0 <= offset < 1022
        assert window.sequence[offset] == reference[position]


def test_window_rejects_sites_that_cannot_share_one_window() -> None:
    """Two sites farther apart than the budget cannot be scored together."""
    reference = "ACGU" * 500
    sites = (
        MutationSite(position=0, wild_type=reference[0], mutant="G"),
        MutationSite(position=1900, wild_type=reference[1900], mutant="G"),
    )
    assert window_for(reference, sites, 1022) is None


@pytest.mark.upstream
def test_reference_sheet_matches_the_locked_row_count(rnagym_checkout: Path) -> None:
    """The pinned reference sheet loads with its recorded shape and type mix."""
    path = rnagym_checkout / "fitness/reference_sheet_final.csv"
    if not path.is_file():
        pytest.skip("pinned RNAGym checkout is not initialized")
    references = load_reference_sheet(path, expected_rows=70)
    assert len(references) == 70
    assert {reference.rna_type for reference in references} == {
        "mRNA-splicing",
        "mRNA-coding",
        "tRNA",
        "Aptamer",
        "Ribozyme",
    }
    assert all(set(reference.reference_sequence) <= set("AUCGN") for reference in references)
    with pytest.raises(AssayError):
        load_reference_sheet(path, expected_rows=69)
