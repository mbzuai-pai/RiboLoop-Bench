"""The two scoring protocols, driven through deterministic fakes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riboloop_bench.rnagym.assays import ASSAY_SCORE_COLUMN, MUTANT_COLUMN, AssayReference
from riboloop_bench.rnagym.scoring import (
    attach_scores,
    build_mutated_sequence,
    prepare_masked_jobs,
    resolve_variant_sequences,
    score_assay_autoregressive,
    score_assay_masked,
    score_assay_variant_masked,
    score_assay_wild_type,
    to_dna,
    window_on_position,
)


def test_masked_scoring_preserves_row_order_and_marks_failures(reference, assay_frame, fake_masked) -> None:
    """Every input row keeps its position; unscorable rows hold NaN."""
    result = score_assay_masked(reference, assay_frame, fake_masked, batch_size=2)

    assert len(result.scores) == len(assay_frame)
    assert result.variants == len(assay_frame)
    # A1G, C2A, and the double mutant are valid; A1U is valid; Z9Q and A2G are not.
    assert result.scored == 4
    assert result.unparsed == 2
    assert np.isnan(result.scores[4]), "a malformed mutant must not receive a score"
    assert np.isnan(result.scores[5]), "a wild-type mismatch must not receive a score"
    assert result.scores[2] > result.scores[0], "the double mutant masks two sites"


def test_masked_scoring_masks_every_site_of_a_variant_jointly(reference, fake_masked) -> None:
    """A multi-site variant reaches the model as one job carrying all its sites."""
    frame = pd.DataFrame({"mutant": ["A1G,C2A,G3U"], "DMS_score": [0.4]})
    score_assay_masked(reference, frame, fake_masked, batch_size=8)

    assert len(fake_masked.batches) == 1
    jobs = fake_masked.batches[0]
    assert len(jobs) == 1, "one variant is one forward pass, not one pass per site"
    assert len(jobs[0].sites) == 3
    assert [site.window_position for site in jobs[0].sites] == [0, 1, 2]


def test_masked_scoring_respects_the_batch_size(reference, fake_masked) -> None:
    """Batches are formed at the configured size."""
    frame = pd.DataFrame({"mutant": [f"{'ACGU'[i % 4]}{i + 1}G" for i in range(8)], "DMS_score": [0.0] * 8})
    valid = [mutant for mutant in frame["mutant"] if reference.reference_sequence[int(mutant[1:-1]) - 1] == mutant[0]]
    score_assay_masked(reference, frame, fake_masked, batch_size=3)
    sizes = [len(batch) for batch in fake_masked.batches]
    assert sum(sizes) == len(valid)
    assert all(size <= 3 for size in sizes)


def test_windowing_shifts_site_coordinates(fake_masked) -> None:
    """A windowed variant reports positions relative to its window."""
    sequence = "ACGU" * 500
    reference = AssayReference(
        dms_id="long",
        rna_type="mRNA-coding",
        reference_sequence=sequence,
        raw_length=len(sequence),
        replaced_characters=0,
    )
    jobs, unparsed, outside = prepare_masked_jobs(reference, ["A1901G"], 1022)
    assert not unparsed and not outside
    assert len(jobs) == 1
    job = jobs[0]
    assert job.windowed is True
    assert len(job.window) == 1022
    assert job.window[job.sites[0].window_position] == "A"


def test_autoregressive_uses_the_sequence_column_and_folds_to_dna(reference, fake_sequence) -> None:
    """The published protocol scores the provided mutated sequence in the DNA alphabet."""
    frame = pd.DataFrame(
        {
            "mutant": ["A1G", "C2A"],
            "DMS_score": [0.2, 0.8],
            "sequence": ["GCGUACGUACGUACGUACGU", "AAGUACGUACGUACGUACGU"],
        }
    )
    result = score_assay_autoregressive(reference, frame, fake_sequence, batch_size=4)
    assert result.scored == 2
    submitted = [sequence for call in fake_sequence.calls for sequence in call]
    assert all("U" not in sequence for sequence in submitted), "a DNA model must not receive uracil"


def test_autoregressive_reconstructs_sequences_when_absent(reference, fake_sequence) -> None:
    """Without a sequence column the mutated sequence is rebuilt from the reference."""
    frame = pd.DataFrame({"mutant": ["A1G"], "DMS_score": [0.2]})
    result = score_assay_autoregressive(reference, frame, fake_sequence)
    assert result.scored == 1
    assert fake_sequence.calls[0][0] == to_dna("GCGUACGUACGUACGUACGU")


def test_autoregressive_batches_are_length_uniform(reference, fake_sequence) -> None:
    """Mixed lengths never share a batch, because padding would bias a per-token mean."""
    frame = pd.DataFrame(
        {
            "mutant": ["A1G", "C2A", "G3U"],
            "DMS_score": [0.1, 0.2, 0.3],
            "sequence": ["ACGT", "ACGTACGT", "TTTT"],
        }
    )
    score_assay_autoregressive(reference, frame, fake_sequence, batch_size=8)
    for call in fake_sequence.calls:
        assert len({len(sequence) for sequence in call}) == 1


def test_resolve_variant_sequences_flags_error_rows(reference) -> None:
    """An upstream ERROR placeholder is unresolved rather than scored."""
    frame = pd.DataFrame({"mutant": ["A1G", "C2A"], "DMS_score": [0.1, 0.2], "sequence": ["ACGU", "ERROR"]})
    sequences, unresolved = resolve_variant_sequences(reference, frame)
    assert unresolved == 1
    assert sequences[1] is None


def test_build_mutated_sequence_applies_every_site(reference) -> None:
    """Reconstruction substitutes at each parsed position."""
    from riboloop_bench.rnagym.assays import parse_mutant

    sites = parse_mutant("A1G,C2A", reference.reference_sequence)
    assert sites is not None
    mutated = build_mutated_sequence(reference.reference_sequence, sites)
    assert mutated.startswith("GA")
    assert len(mutated) == len(reference.reference_sequence)


def test_attach_scores_emits_the_expected_columns(reference, assay_frame, fake_masked) -> None:
    """A prediction file carries the mutant, the assay value, and one score column."""
    result = score_assay_masked(reference, assay_frame, fake_masked)
    output = attach_scores(assay_frame, result, "RNA-FM_score")
    assert list(output.columns) == ["mutant", "DMS_score", "RNA-FM_score"]
    assert len(output) == len(assay_frame)


def test_wild_type_scoring_needs_one_pass_per_window(reference, assay_frame, fake_wild_type) -> None:
    """A whole assay inside the budget costs exactly one forward pass, not one per variant."""
    result = score_assay_wild_type(reference, assay_frame, fake_wild_type)

    assert len(fake_wild_type.windows) == 1, "an unwindowed assay must reuse one probability table"
    assert fake_wild_type.batches == [1]
    assert fake_wild_type.windows[0] == reference.reference_sequence
    assert result.scored == 4
    assert result.unparsed == 2
    assert "forward_passes=1" in result.notes


def test_wild_type_scoring_preserves_row_order_and_nan_policy(reference, assay_frame, fake_wild_type) -> None:
    """Unscorable rows keep their position and hold NaN, as in the masked protocol."""
    import numpy as np

    result = score_assay_wild_type(reference, assay_frame, fake_wild_type)
    assert len(result.scores) == len(assay_frame)
    assert np.isnan(result.scores[4]), "a malformed mutant must not receive a score"
    assert np.isnan(result.scores[5]), "a wild-type mismatch must not receive a score"


def test_wild_type_and_masked_disagree_on_multi_site_variants(reference, fake_wild_type, fake_masked) -> None:
    """The two estimators are genuinely different, which is why both are reported."""
    frame = pd.DataFrame({"mutant": ["A1G", "A1G,C2A"], "DMS_score": [0.1, 0.2]})
    wt = score_assay_wild_type(reference, frame, fake_wild_type)
    masked = score_assay_masked(reference, frame, fake_masked)
    assert wt.scored == masked.scored == 2
    assert wt.scores != masked.scores


def test_wild_type_scoring_windows_long_sequences(fake_wild_type) -> None:
    """A sequence past the budget still yields one pass per distinct window, not per variant."""
    from riboloop_bench.rnagym.assays import AssayReference

    sequence = "ACGU" * 500
    long_reference = AssayReference(
        dms_id="long",
        rna_type="mRNA-coding",
        reference_sequence=sequence,
        raw_length=len(sequence),
        replaced_characters=0,
    )
    scorer = type(fake_wild_type)(nucleotide_limit=1022)
    # Two variants near the same position share a window; a distant one needs its own.
    # The sequence repeats ACGU, so position 1902 (one-based) holds C, not A.
    frame = pd.DataFrame({"mutant": ["A1901G", "C1902A", "A1G"], "DMS_score": [0.1, 0.2, 0.3]})
    result = score_assay_wild_type(long_reference, frame, scorer)
    assert result.scored == 3
    assert result.windowed == 3
    assert len(scorer.windows) == 2, "windows are deduplicated by start offset"
    assert scorer.batches == [2], "distinct windows go through in one batch, not one pass each"


def test_wild_type_windows_are_batched_not_issued_one_by_one(fake_wild_type) -> None:
    """Many distinct windows are grouped, which is what makes this path cheaper than masking."""
    from riboloop_bench.rnagym.assays import AssayReference

    sequence = "ACGU" * 500
    long_reference = AssayReference(
        dms_id="long",
        rna_type="mRNA-coding",
        reference_sequence=sequence,
        raw_length=len(sequence),
        replaced_characters=0,
    )
    mutants = [f"{sequence[p]}{p + 1}G" for p in range(0, 400, 4)]
    frame = pd.DataFrame({"mutant": mutants, "DMS_score": [0.0] * len(mutants)})
    scorer = type(fake_wild_type)(nucleotide_limit=1022)
    result = score_assay_wild_type(long_reference, frame, scorer, batch_size=16)
    assert result.scored == len(mutants)
    assert max(scorer.batches) <= 16
    assert len(scorer.batches) < len(mutants), "batching must reduce the number of forward passes"


def test_variant_masked_scores_each_position_in_the_mutated_background(
    reference: AssayReference, fake_variant_masked
) -> None:
    """Each mutated position is masked in a background carrying the variant's other edits.

    This is what separates the v0.2 estimator from the joint one: for a double mutant the
    context scored at one site must already contain the other site's mutant base.
    """
    frame = pd.DataFrame({MUTANT_COLUMN: ["A1G,C2U"], ASSAY_SCORE_COLUMN: [1.0]})
    result = score_assay_variant_masked(reference, frame, fake_variant_masked)

    assert result.scored == 1
    assert result.unparsed == 0
    assert result.failed == 0
    # Two mutated positions, so two masked contexts, both from the doubly mutated sequence.
    assert len(fake_variant_masked.contexts) == 2
    wild = reference.reference_sequence
    mutated = "G" + "U" + wild[2:]
    for context, _offset in fake_variant_masked.contexts:
        assert context == mutated, "the background must carry every mutation of the variant"
    assert sorted(offset for _, offset in fake_variant_masked.contexts) == [0, 1]


def test_variant_masked_deduplicates_shared_masked_contexts(reference: AssayReference, fake_variant_masked) -> None:
    """Variants differing only at the masked position share one forward pass."""
    frame = pd.DataFrame({MUTANT_COLUMN: ["A1G", "A1C", "A1U"], ASSAY_SCORE_COLUMN: [1.0, 2.0, 3.0]})
    result = score_assay_variant_masked(reference, frame, fake_variant_masked)

    assert result.scored == 3
    # All three mask position 1 of a background that differs only there, so after masking
    # the contexts are identical and only one pass is needed.
    assert len(fake_variant_masked.contexts) == 1
    assert "forward_passes=1" in result.notes


def test_variant_masked_windows_on_the_scored_position(reference: AssayReference, fake_variant_masked) -> None:
    """A sequence over budget is windowed around each scored position, which stays inside."""
    scorer = type(fake_variant_masked)(nucleotide_limit=8)
    frame = pd.DataFrame({MUTANT_COLUMN: ["A17G"], ASSAY_SCORE_COLUMN: [1.0]})
    result = score_assay_variant_masked(reference, frame, scorer)

    assert result.scored == 1
    assert result.windowed == 1
    ((context, offset),) = scorer.contexts
    assert len(context) == 8
    assert 0 <= offset < len(context)
    # The scored position carries the mutant base in the background handed to the model.
    assert context[offset] == "G"


def test_window_on_position_keeps_the_position_and_clamps_to_the_end() -> None:
    """The window is centred where it can be and clamped at the ends, never losing the site."""
    sequence = "".join("ACGU"[index % 4] for index in range(100))
    window, start = window_on_position(sequence, 50, 10)
    assert len(window) == 10
    assert start <= 50 < start + 10
    # Near the 3' end the window is pulled back so it stays full length.
    window, start = window_on_position(sequence, 98, 10)
    assert len(window) == 10
    assert start == 90
    # Shorter than the budget is returned whole.
    assert window_on_position("ACGU", 2, 10) == ("ACGU", 0)


def test_wt_fill_masks_individual_wild_type_sites_and_reuses_them(reference, fake_variant_masked) -> None:
    """WT-fill is additive across sites and never exposes a different mutant base."""
    frame = pd.DataFrame({MUTANT_COLUMN: ["A1G", "C2U", "A1G,C2U", "A1C,C2U"]})
    result = score_assay_variant_masked(reference, frame, fake_variant_masked, strategy="wt-fill", batch_size=1)
    assert result.scored == 4
    assert fake_variant_masked.contexts == [(reference.reference_sequence, 0), (reference.reference_sequence, 1)]
    assert result.scores[2] == pytest.approx(result.scores[0] + result.scores[1])
    assert "forward_passes=2" in result.notes


def test_wt_fill_matches_mut_fill_for_single_substitutions(reference, fake_variant_masked) -> None:
    frame = pd.DataFrame({MUTANT_COLUMN: ["A1G", "C2U"]})
    wt = score_assay_variant_masked(reference, frame, fake_variant_masked, strategy="wt-fill")
    mut = score_assay_variant_masked(reference, frame, type(fake_variant_masked)(), strategy="mut-fill")
    assert wt.scores == pytest.approx(mut.scores)
