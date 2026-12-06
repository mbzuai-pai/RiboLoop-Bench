"""The zero-shot scoring protocols, kept independent of any particular model.

A variant's score depends as much on the estimator as on the model, and RNAGym has used
several. Each is implemented here so that a claim about a model can be separated from a
claim about how it was scored.

masked marginals, joint
    For a bidirectional masked language model. Every mutated position of *one* variant is
    masked simultaneously in a single forward pass on the *wild type*, and the score is the
    sum over its sites of ``log p(mutant) - log p(wild type)`` read from that pass. No
    mutation is ever visible in the context.

masked marginals, per variant position (mut-fill)
    Each mutated position is masked
    *one at a time* in the *variant's own* sequence, so a multi-mutant's remaining mutations
    stay in the context, and the per-position log-ratios are summed. A k-site variant costs
    k forward passes rather than one, but two variants differing only at the masked position
    share a masked context, so the passes are deduplicated.

masked marginals, wild-type context (wt-fill)
    Mask each mutated position separately in the wild-type sequence and sum the same
    log-ratios. Other mutated sites retain wild-type bases. RNAGym v0.2 uses this strategy
    for its leaderboard. Every variant shares the same masked WT context at a given site.

wild-type marginals
    Also for a bidirectional encoder, but from a single *unmasked* forward pass on the wild
    type: the variant's score reads the same log-ratio out of that one probability table.
    It is far cheaper — one pass per distinct window rather than per variant — and it is the
    estimator RNAGym's *published* RNA-FM and RNAErnie predictions were produced with, so it
    is the only way to place a row beside the numbers printed in the paper. RNAGym has since
    treated it as a defect for RNA-FM and rescored that row per-position; the paper's table
    and the current leaderboard therefore disagree about the same checkpoint.

    The masked estimators agree on single substitutions; the unmasked estimator need not.

autoregressive mean log-likelihood
    For a causal genomic language model, which cannot be asked for a masked marginal. The
    full mutated sequence is scored and the variant's value is the mean per-token log
    probability. Upstream feeds these models DNA, so ``U`` is folded back to ``T``.

Both protocols are sign-agnostic downstream: :mod:`riboloop_bench.rnagym.metrics` takes absolute
correlations, so a scorer's polarity never has to be reconciled.

Model families plug in through :class:`MaskedScorer` and :class:`SequenceScorer`. This
module owns every protocol decision — cleaning, parsing, windowing, batching, and the
missing-value policy — so those decisions are tested once, on CPU, against fake scorers
rather than once per model family.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from riboloop_bench.models.spec import AUTOREGRESSIVE as AUTOREGRESSIVE
from riboloop_bench.models.spec import MASKED_MARGINALS as MASKED_MARGINALS
from riboloop_bench.models.spec import MASKED_MARGINALS_VARIANT as MASKED_MARGINALS_VARIANT
from riboloop_bench.models.spec import SCORING_MODES as SCORING_MODES
from riboloop_bench.models.spec import WT_MARGINALS as WT_MARGINALS
from riboloop_bench.rnagym.assays import (
    ASSAY_SCORE_COLUMN,
    MUTANT_COLUMN,
    SEQUENCE_COLUMN,
    AssayReference,
    MutationSite,
    parse_mutant,
    window_for,
)


class ScoringError(ValueError):
    """Raised when a scoring request violates the protocol."""


@dataclass(frozen=True)
class SiteRequest:
    """One masked site, in window coordinates."""

    window_position: int
    wild_type: str
    mutant: str


@dataclass(frozen=True)
class VariantJob:
    """One variant prepared for a masked forward pass."""

    row_index: int
    window: str
    sites: tuple[SiteRequest, ...]
    window_start: int
    windowed: bool


@runtime_checkable
class MaskedScorer(Protocol):
    """A bidirectional model that can score jointly masked sites."""

    @property
    def nucleotide_limit(self) -> int:
        """Longest input in nucleotides, excluding boundary tokens."""

    def score_masked_batch(self, jobs: Sequence[VariantJob]) -> list[float]:
        """Return one summed log-ratio per job, in job order."""


@runtime_checkable
class VariantMaskedScorer(Protocol):
    """A bidirectional model that can score a single masked position at a time."""

    @property
    def nucleotide_limit(self) -> int:
        """Longest input in nucleotides, excluding boundary tokens."""

    def masked_site_log_probs_batch(
        self, contexts: Sequence[str], offsets: Sequence[int], bases: Sequence[str]
    ) -> list[dict[str, float]]:
        """Mask one position per context and return its per-base log probabilities.

        ``offsets`` are nucleotide indices into the matching context. A context whose
        offset falls outside the encoded sequence yields an empty mapping rather than a
        wrong number.
        """


@runtime_checkable
class WildTypeScorer(Protocol):
    """A bidirectional model that can return per-position log probabilities of windows."""

    @property
    def nucleotide_limit(self) -> int:
        """Longest input in nucleotides, excluding boundary tokens."""

    def window_log_probs_batch(self, windows: Sequence[str], bases: Sequence[str]) -> list[dict[str, list[float]]]:
        """Return one per-base log-probability table per window, in order."""


@runtime_checkable
class SequenceScorer(Protocol):
    """A causal model that can score whole sequences."""

    @property
    def nucleotide_limit(self) -> int:
        """Longest input in nucleotides."""

    def score_sequences(self, sequences: Sequence[str]) -> list[float]:
        """Return one mean per-token log probability per sequence, in order."""


@dataclass
class AssayScoreResult:
    """Scores and accounting for one model on one assay."""

    dms_id: str
    scores: list[float]
    variants: int
    scored: int = 0
    unparsed: int = 0
    outside_window: int = 0
    windowed: int = 0
    failed: int = 0
    notes: list[str] = field(default_factory=list)

    def as_provenance(self) -> dict[str, object]:
        """Return the accounting fields recorded alongside the scores."""
        return {
            "dms_id": self.dms_id,
            "variants": self.variants,
            "scored": self.scored,
            "unparsed": self.unparsed,
            "outside_window": self.outside_window,
            "windowed": self.windowed,
            "failed": self.failed,
            "notes": list(self.notes),
        }


def prepare_masked_jobs(
    reference: AssayReference,
    mutants: Sequence[str],
    nucleotide_limit: int,
) -> tuple[list[VariantJob], list[int], list[int]]:
    """Turn normalized mutant strings into masked forward-pass jobs.

    Returns:
        The prepared jobs, the row indices whose mutant string could not be parsed, and
        the row indices whose mutated positions fell outside the model's window.
    """
    jobs: list[VariantJob] = []
    unparsed: list[int] = []
    outside: list[int] = []
    for row_index, mutant in enumerate(mutants):
        sites = parse_mutant(str(mutant), reference.reference_sequence)
        if sites is None:
            unparsed.append(row_index)
            continue
        window = window_for(reference.reference_sequence, sites, nucleotide_limit)
        if window is None:
            outside.append(row_index)
            continue
        jobs.append(
            VariantJob(
                row_index=row_index,
                window=window.sequence,
                sites=tuple(
                    SiteRequest(
                        window_position=site.position - window.start,
                        wild_type=site.wild_type,
                        mutant=site.mutant,
                    )
                    for site in sites
                ),
                window_start=window.start,
                windowed=window.windowed,
            )
        )
    return jobs, unparsed, outside


def score_assay_masked(
    reference: AssayReference,
    frame: pd.DataFrame,
    scorer: MaskedScorer,
    *,
    batch_size: int = 64,
) -> AssayScoreResult:
    """Score one assay with the masked-marginals protocol.

    Args:
        reference: The assay's cleaned reference row.
        frame: Loaded assay table with a normalized ``mutant`` column.
        scorer: Masked model adapter.
        batch_size: Variants per forward pass; upstream uses 64.

    Returns:
        One score per input row. Rows that could not be scored hold ``NaN``, which is what
        the metric layer then drops, so the row order of the assay table is preserved.
    """
    if batch_size < 1:
        raise ScoringError(f"batch_size must be positive, got {batch_size}")
    mutants = [str(value) for value in frame[MUTANT_COLUMN].tolist()]
    result = AssayScoreResult(dms_id=reference.dms_id, scores=[float("nan")] * len(mutants), variants=len(mutants))

    jobs, unparsed, outside = prepare_masked_jobs(reference, mutants, scorer.nucleotide_limit)
    result.unparsed = len(unparsed)
    result.outside_window = len(outside)
    result.windowed = sum(1 for job in jobs if job.windowed)

    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        values = scorer.score_masked_batch(batch)
        if len(values) != len(batch):
            raise ScoringError(f"scorer returned {len(values)} scores for {len(batch)} jobs")
        for job, value in zip(batch, values, strict=True):
            if value is None or not np.isfinite(value):
                result.failed += 1
                continue
            result.scores[job.row_index] = float(value)
            result.scored += 1
    return result


def window_on_position(sequence: str, position: int, budget: int) -> tuple[str, int]:
    """Window ``sequence`` to ``budget`` nucleotides, centred on ``position``.

    The scored position is always inside the returned window. Other mutations of a
    multi-mutant may fall outside it, which is inherent to windowing rather than a failure,
    so no variant is dropped on that account.

    Returns:
        The window and its start offset in ``sequence``.
    """
    if len(sequence) <= budget:
        return sequence, 0
    start = max(0, position - budget // 2)
    end = min(len(sequence), start + budget)
    start = max(0, end - budget)
    return sequence[start:end], start


@dataclass(frozen=True)
class VariantMaskedTasks:
    """Deduplicated masked contexts for one assay, plus the bookkeeping to reduce them.

    ``tasks[k]`` lists the ``(row_index, wild_base, mutant_base)`` triples scored from
    context ``k``, so a caller may forward any subset of the contexts and still reduce the
    partial sums correctly -- which is what lets the work be split across accelerators.
    """

    contexts: list[str]
    offsets: list[int]
    tasks: list[list[tuple[int, str, str]]]
    parsed: list[int]
    unparsed: int
    windowed: int


def build_variant_masked_tasks(
    reference: AssayReference,
    mutants: Sequence[str],
    budget: int,
    *,
    strategy: Literal["mut-fill", "wt-fill"] = "mut-fill",
) -> VariantMaskedTasks:
    """Expand each variant into one masked context per mutated position, deduplicated.

    The base at a scored offset is excluded from the deduplication key because the mask
    token replaces it, so variants differing only there share a single forward pass.
    """
    index: dict[tuple[str, str, int], int] = {}
    contexts: list[str] = []
    offsets: list[int] = []
    tasks: list[list[tuple[int, str, str]]] = []
    parsed: list[int] = []
    unparsed = 0
    windowed = 0

    for row_index, mutant in enumerate(mutants):
        sites = parse_mutant(str(mutant), reference.reference_sequence)
        if sites is None:
            unparsed += 1
            continue
        mutated = (
            reference.reference_sequence
            if strategy == "wt-fill"
            else build_mutated_sequence(reference.reference_sequence, sites)
        )
        was_windowed = False
        for site in sites:
            window, start = window_on_position(mutated, site.position, budget)
            if len(window) != len(mutated):
                was_windowed = True
            offset = site.position - start
            key = (window[:offset], window[offset + 1 :], offset)
            slot = index.get(key)
            if slot is None:
                slot = len(contexts)
                index[key] = slot
                contexts.append(window)
                offsets.append(offset)
                tasks.append([])
            tasks[slot].append((row_index, site.wild_type, site.mutant))
        if was_windowed:
            windowed += 1
        parsed.append(row_index)

    return VariantMaskedTasks(
        contexts=contexts,
        offsets=offsets,
        tasks=tasks,
        parsed=parsed,
        unparsed=unparsed,
        windowed=windowed,
    )


def score_assay_variant_masked(
    reference: AssayReference,
    frame: pd.DataFrame,
    scorer: VariantMaskedScorer,
    *,
    batch_size: int = 512,
    bases: Sequence[str] = ("A", "U", "C", "G", "-", "N"),
    strategy: Literal["mut-fill", "wt-fill"] = "mut-fill",
) -> AssayScoreResult:
    """Mask one mutated site at a time in the selected background, then sum log-ratios.

    ``mut-fill`` retains the variant's other edits. ``wt-fill`` retains WT bases at every
    other site and is the RNAGym v0.2 leaderboard strategy. Both use the same single-site
    mask adapter; neither uses unmasked WT probabilities.

    A k-site variant therefore needs k passes rather than one. Two variants that differ only
    at the masked position present the identical masked context, so contexts are
    deduplicated and each is forwarded once.
    """
    if batch_size < 1:
        raise ScoringError(f"batch_size must be positive, got {batch_size}")
    mutants = [str(value) for value in frame[MUTANT_COLUMN].tolist()]
    result = AssayScoreResult(dms_id=reference.dms_id, scores=[float("nan")] * len(mutants), variants=len(mutants))

    prepared = build_variant_masked_tasks(reference, mutants, scorer.nucleotide_limit, strategy=strategy)
    result.unparsed = prepared.unparsed
    result.windowed = prepared.windowed

    totals = [0.0] * len(mutants)
    broken: set[int] = set()
    for start in range(0, len(prepared.contexts), batch_size):
        stop = start + batch_size
        chunk = prepared.contexts[start:stop]
        computed = scorer.masked_site_log_probs_batch(chunk, prepared.offsets[start:stop], bases)
        if len(computed) != len(chunk):
            raise ScoringError(f"scorer returned {len(computed)} tables for {len(chunk)} contexts")
        for position, table in enumerate(computed):
            for row_index, wild_base, mutant_base in prepared.tasks[start + position]:
                if mutant_base not in table or wild_base not in table:
                    broken.add(row_index)
                    continue
                totals[row_index] += table[mutant_base] - table[wild_base]

    for row_index in prepared.parsed:
        if row_index in broken:
            result.failed += 1
            continue
        result.scores[row_index] = totals[row_index]
        result.scored += 1
    result.notes.append(f"forward_passes={len(prepared.contexts)}")
    result.notes.append(f"masked_positions={sum(len(entry) for entry in prepared.tasks)}")
    return result


def score_assay_wild_type(
    reference: AssayReference,
    frame: pd.DataFrame,
    scorer: WildTypeScorer,
    *,
    batch_size: int = 64,
    bases: Sequence[str] = ("A", "U", "C", "G", "-", "N"),
) -> AssayScoreResult:
    """Score one assay from unmasked wild-type passes.

    An assay within the model's budget has exactly one window, so it costs a single forward
    pass whose probability table then serves every variant. A longer assay is different: the
    window is centred on each variant's own sites, so nearly every variant has its own
    window. Those windows are deduplicated and then batched — without batching this path
    would issue one forward pass per variant and be *slower* than masking, which batches
    sixty-four variants at a time.
    """
    if batch_size < 1:
        raise ScoringError(f"batch_size must be positive, got {batch_size}")
    mutants = [str(value) for value in frame[MUTANT_COLUMN].tolist()]
    result = AssayScoreResult(dms_id=reference.dms_id, scores=[float("nan")] * len(mutants), variants=len(mutants))

    prepared: list[tuple[int, tuple[MutationSite, ...], int]] = []
    starts: dict[int, str] = {}
    for row_index, mutant in enumerate(mutants):
        sites = parse_mutant(mutant, reference.reference_sequence)
        if sites is None:
            result.unparsed += 1
            continue
        window = window_for(reference.reference_sequence, sites, scorer.nucleotide_limit)
        if window is None:
            result.outside_window += 1
            continue
        if window.windowed:
            result.windowed += 1
        starts.setdefault(window.start, window.sequence)
        prepared.append((row_index, sites, window.start))

    tables: dict[int, dict[str, list[float]]] = {}
    unique = sorted(starts)
    for offset in range(0, len(unique), batch_size):
        chunk = unique[offset : offset + batch_size]
        computed = scorer.window_log_probs_batch([starts[start] for start in chunk], bases)
        if len(computed) != len(chunk):
            raise ScoringError(f"scorer returned {len(computed)} tables for {len(chunk)} windows")
        tables.update(dict(zip(chunk, computed, strict=True)))

    for row_index, sites, start in prepared:
        table = tables[start]
        total = 0.0
        ok = True
        for site in sites:
            if site.mutant not in table or site.wild_type not in table:
                ok = False
                break
            position = site.position - start
            total += table[site.mutant][position] - table[site.wild_type][position]
        if not ok:
            result.failed += 1
            continue
        result.scores[row_index] = total
        result.scored += 1

    result.notes.append(f"forward_passes={len(unique)}")
    return result


def to_dna(sequence: str) -> str:
    """Fold an RNA sequence to the DNA alphabet the causal baselines expect."""
    return sequence.strip().upper().replace("U", "T")


def build_mutated_sequence(reference: str, sites: Sequence[MutationSite]) -> str:
    """Apply substitutions to the reference sequence."""
    characters = list(reference)
    for site in sites:
        characters[site.position] = site.mutant
    return "".join(characters)


def resolve_variant_sequences(
    reference: AssayReference,
    frame: pd.DataFrame,
) -> tuple[list[str | None], int]:
    """Resolve the full mutated sequence of every row for autoregressive scoring.

    Upstream reads the assay table's own ``sequence`` column. When that column is absent
    the sequence is reconstructed from the reference and the parsed mutant string, which
    keeps the protocol available on distributions that ship only ``mutant``.

    Returns:
        One sequence per row, ``None`` where it could not be resolved, and the number of
        unresolved rows.
    """
    if SEQUENCE_COLUMN in frame.columns:
        raw = frame[SEQUENCE_COLUMN].tolist()
        sequences: list[str | None] = []
        unresolved = 0
        for value in raw:
            text = "" if value is None else str(value).strip()
            if not text or text.upper() == "ERROR" or text.lower() == "nan":
                sequences.append(None)
                unresolved += 1
            else:
                sequences.append(to_dna(text))
        return sequences, unresolved

    sequences = []
    unresolved = 0
    for mutant in frame[MUTANT_COLUMN].tolist():
        sites = parse_mutant(str(mutant), reference.reference_sequence)
        if sites is None:
            sequences.append(None)
            unresolved += 1
            continue
        sequences.append(to_dna(build_mutated_sequence(reference.reference_sequence, sites)))
    return sequences, unresolved


def score_assay_autoregressive(
    reference: AssayReference,
    frame: pd.DataFrame,
    scorer: SequenceScorer,
    *,
    batch_size: int = 8,
) -> AssayScoreResult:
    """Score one assay with the autoregressive mean-log-likelihood protocol.

    Sequences are grouped by length before batching. A mean over per-token log
    probabilities is only comparable across a batch when the batch is not padded, so
    mixing lengths in one forward pass would silently bias long variants.
    """
    if batch_size < 1:
        raise ScoringError(f"batch_size must be positive, got {batch_size}")
    sequences, unresolved = resolve_variant_sequences(reference, frame)
    result = AssayScoreResult(
        dms_id=reference.dms_id,
        scores=[float("nan")] * len(sequences),
        variants=len(sequences),
        unparsed=unresolved,
    )

    by_length: dict[int, list[int]] = {}
    for row_index, sequence in enumerate(sequences):
        if sequence is None:
            continue
        if len(sequence) > scorer.nucleotide_limit:
            result.outside_window += 1
            continue
        by_length.setdefault(len(sequence), []).append(row_index)

    for _, row_indices in sorted(by_length.items()):
        for start in range(0, len(row_indices), batch_size):
            chunk = row_indices[start : start + batch_size]
            batch = [sequences[row_index] for row_index in chunk]
            values = scorer.score_sequences([sequence for sequence in batch if sequence is not None])
            if len(values) != len(chunk):
                raise ScoringError(f"scorer returned {len(values)} scores for {len(chunk)} sequences")
            for row_index, value in zip(chunk, values, strict=True):
                if value is None or not np.isfinite(value):
                    result.failed += 1
                    continue
                result.scores[row_index] = float(value)
                result.scored += 1
    return result


def attach_scores(frame: pd.DataFrame, result: AssayScoreResult, score_column: str) -> pd.DataFrame:
    """Return the assay table with one model's score column appended.

    The emitted frame carries only the columns the metric layer and the official merger
    need, so a prediction file stays small and its provenance stays unambiguous.
    """
    columns = [MUTANT_COLUMN, ASSAY_SCORE_COLUMN]
    present = [column for column in columns if column in frame.columns]
    output = frame[present].copy()
    output[score_column] = result.scores
    return output
