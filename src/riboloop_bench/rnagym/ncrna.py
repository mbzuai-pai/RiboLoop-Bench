"""The per-assay scorer behind ``riboloop-bench rnagym score``.

Any carded model, an explicit single-site masked-background strategy (mut-fill or wt-fill) and an
assay scope: the 31 non-coding assays, or all 70.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from riboloop_bench.common.io import write_atomic
from riboloop_bench.models import card_from_args, load_model
from riboloop_bench.rnagym.assays import assay_table_path, load_assay_table, load_reference_sheet
from riboloop_bench.rnagym.scoring import MASKED_MARGINALS_VARIANT, VariantMaskedScorer, score_assay_variant_masked

NCRNA_TYPES = ("Ribozyme", "tRNA", "Aptamer")


def signed_spearman(frame: pd.DataFrame, score_column: str = "model_score") -> tuple[float, int]:
    """Preserve correlation sign and count only paired finite measurements."""
    values = frame[["DMS_score", score_column]].to_numpy(dtype=float)
    values = values[np.isfinite(values).all(axis=1)]
    if len(values) < 2:
        return float("nan"), len(values)
    return float(spearmanr(values[:, 0], values[:, 1]).statistic), len(values)


def score(args: argparse.Namespace) -> int:
    """Score the selected assays with one carded model and write per-assay files and signed Spearman.

    Each finished assay file is reused on a rerun, but only if it holds the same strategy and the same
    variant rows; anything else stops the run rather than mixing estimators in one directory.
    """
    card = card_from_args(args)
    card = replace(
        card, nucleotide_limit=args.nucleotide_limit or card.nucleotide_limit, dtype=args.dtype or card.dtype
    )
    name, limit = args.name or card.alias, card.nucleotide_limit
    references = load_reference_sheet(args.reference_sheet)
    if args.scope == "ncrna":
        references = [ref for ref in references if ref.rna_type in NCRNA_TYPES]
    if args.assay:
        selected = set(args.assay)
        references = [ref for ref in references if ref.dms_id in selected]
        if {ref.dms_id for ref in references} != selected:
            raise ValueError("Unknown assay or assay outside the requested scope")
    if args.scope == "ncrna" and any(ref.length > limit for ref in references):
        raise ValueError("This ncRNA run requires full-length constructs")
    if args.batch_size < 1 or limit < 1:
        raise ValueError("Batch size and nucleotide limit must be positive")
    if args.max_batch_tokens is not None and any(
        min(ref.length, limit) + 2 > args.max_batch_tokens for ref in references
    ):
        raise ValueError("Token budget cannot hold one model input")
    tables = {ref.dms_id: assay_table_path(args.assays_dir, ref.dms_id) for ref in references}
    missing = sorted(dms_id for dms_id, path in tables.items() if path is None)
    if missing:
        raise ValueError(f"No <DMS_ID>.csv or .parquet variant table in --assays-dir for: {', '.join(missing)}")
    adapter = load_model(card, path=args.model_path, scoring_mode=MASKED_MARGINALS_VARIANT, device="cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    try:
        for reference in references:
            batch_size = args.batch_size
            if args.max_batch_tokens is not None:
                batch_size = min(batch_size, args.max_batch_tokens // (min(reference.length, limit) + 2))
            frame = load_assay_table(cast(Path, tables[reference.dms_id]))
            if args.limit is not None:
                frame = frame.iloc[: args.limit].copy()
            output = args.output_dir / f"{reference.dms_id}.csv"
            if output.exists():
                saved = pd.read_csv(output)
                if "score_strategy" not in saved or set(saved["score_strategy"]) != {args.strategy}:
                    raise ValueError("Saved scores lack the requested strategy; use a separate output directory")
                if saved["mutant"].tolist() != frame["mutant"].tolist():
                    raise ValueError(f"Saved variant rows differ: {reference.dms_id}")
                frame["model_score"] = saved["model_score"].to_numpy()
            else:
                print(f"SCORING {name} {reference.dms_id} variants={len(frame)} batch_size={batch_size}", flush=True)
                result = score_assay_variant_masked(
                    reference,
                    frame,
                    cast(VariantMaskedScorer, adapter),
                    batch_size=batch_size,
                    strategy=args.strategy,
                )
                if result.scored != len(frame):
                    raise ValueError(f"Incomplete scores for {reference.dms_id}: {result.scored}/{len(frame)}")
                if not np.isfinite(result.scores).all():
                    raise ValueError(f"Non-finite scores for {reference.dms_id}")
                frame["model_score"] = result.scores
                frame["score_strategy"] = args.strategy
                write_atomic(output, partial(frame.to_csv, index=False))
            rho, n = signed_spearman(frame)
            rows.append(
                {
                    "model": name,
                    "assay": reference.dms_id,
                    "rna_type": reference.rna_type,
                    "spearman": rho,
                    "n_scored": n,
                    "n_variants": len(frame),
                    "score_strategy": args.strategy,
                    "nucleotide_limit": limit,
                    "n_windowed": len(frame) if reference.length > limit else 0,
                }
            )
            pd.DataFrame(rows).to_csv(args.output_dir / "assay_results.csv", index=False)
            print(f"DONE {name} {reference.dms_id} signed_spearman={rho:.6f} n={n}", flush=True)
    finally:
        adapter.close()
    return 0
