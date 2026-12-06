"""Combine completed RNA-LLM Folding summaries into one cross-model table.

Every source is a folding ``summary/`` directory holding the two leaderboards that ``folding summarize``
writes (``leaderboard.csv`` and ``archiveii_family_leaderboard.csv``, or their earlier names). Every *point*
selects one model from one source; repeated runs of the same model stay as distinct rows. For each point the
four main tracks are the strict per-RNA median F1 and ``LOFO`` is the unweighted mean of the nine ArchiveII
family median F1 values.

Before rendering, the builder asserts that each point has all four tracks and nine families with
the released test counts, that all values are finite and in ``[0, 1]``, and that the paper's
published baseline rows (``source == "paper"``) agree to ``1e-12`` across every source table.

The run list is a YAML config (see ``configs/analysis/folding_table.example.yaml``)::

    sources:            # key -> summary directory (relative paths resolve against the config)
      baselines: path/to/summary
    highlight_source: baselines   # optional: its labels are bolded
    expect_rows: 25               # optional sanity count
    points:
      - {group: Baselines, label: RNA-FM, run: published, source: baselines, model: RNA-FM}
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riboloop_bench.common.config import load_yaml
from riboloop_bench.folding.config import FAMILY_LEADERBOARD, LEADERBOARD, summary_file

TRACKS = ["ArchiveII-kfold", "bpRNA", "bpRNA-new", "PDB-RNA"]
FAMILIES = ["16s", "23s", "5s", "RNaseP", "grp1", "srp", "tRNA", "telomerase", "tmRNA"]
COUNTS = {"ArchiveII-kfold": 3864, "bpRNA": 1305, "bpRNA-new": 5401, "PDB-RNA": 62}
FAMILY_COUNTS = {
    "16s": 66,
    "23s": 15,
    "5s": 1283,
    "RNaseP": 454,
    "grp1": 74,
    "srp": 918,
    "tRNA": 557,
    "telomerase": 35,
    "tmRNA": 462,
}
METRICS = [*TRACKS, "LOFO"]

DEFAULT_HEADERS = {
    "group": "Group",
    "label": "Model / readout",
    "run": "Run",
    "family_label": "Model / run",
    "columns": ["ArchiveII", "bpRNA TS0", "bpRNA-new", "PDB-RNA", "LOFO macro"],
}


@dataclass(frozen=True)
class Point:
    """One measured row: ``model`` read from ``source``."""

    group: str
    label: str
    run: str
    source: str
    model: str


@dataclass
class TableConfig:
    """Parsed builder config."""

    sources: dict[str, Path]
    points: list[Point]
    highlight_source: str | None = None
    expect_rows: int | None = None
    consistency_reference: str | None = None
    headers: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_HEADERS))
    family_label_format: str = "{label} ({run})"
    family_group_prefixes: list[str] = field(default_factory=list)


def load_config(path: str | Path) -> TableConfig:
    """Read a YAML table config; relative source paths resolve against the config's directory."""
    path = Path(path)
    doc = load_yaml(path)
    base = path.parent
    sources = {str(k): (base / v if not Path(v).is_absolute() else Path(v)) for k, v in doc["sources"].items()}
    points = [Point(**{k: str(v) for k, v in p.items()}) for p in doc["points"]]
    headers = dict(DEFAULT_HEADERS)
    headers.update(doc.get("headers") or {})
    return TableConfig(
        sources=sources,
        points=points,
        highlight_source=doc.get("highlight_source"),
        expect_rows=doc.get("expect_rows"),
        consistency_reference=doc.get("consistency_reference"),
        headers=headers,
        family_label_format=doc.get("family_label_format", "{label} ({run})"),
        family_group_prefixes=list(doc.get("family_group_prefixes") or []),
    )


def read_sources(sources: Mapping[str, Path]) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """``key -> (main leaderboard, family leaderboard)``."""
    return {
        key: (pd.read_csv(summary_file(path, LEADERBOARD)), pd.read_csv(summary_file(path, FAMILY_LEADERBOARD)))
        for key, path in sources.items()
    }


def build_rows(
    points: Sequence[Point], frames: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]]
) -> list[dict[str, Any]]:
    """One record per point with ``scores`` (four tracks + LOFO) and ``family_scores``.

    Raises:
        AssertionError: on missing tracks/families, unexpected test counts or out-of-range values.
    """
    rows = []
    for p in points:
        main, family = frames[p.source]
        main = main[main.model == p.model].set_index("track")
        family = family[family.model == p.model].set_index("family")
        _check(len(main) == 4 and set(main.index) == set(TRACKS), (p.source, p.model))
        _check(len(family) == 9 and set(family.index) == set(FAMILIES), (p.source, p.model))
        _check(main.n.astype(int).to_dict() == COUNTS, (p.source, p.model, "track counts"))
        _check(family.n.astype(int).to_dict() == FAMILY_COUNTS, (p.source, p.model, "family counts"))
        values = main.loc[TRACKS, "median_F1"].astype(float).tolist()
        fvalues = family.loc[FAMILIES, "median_F1"].astype(float).tolist()
        _check(
            bool(np.isfinite(values + fvalues).all()) and all(0 <= x <= 1 for x in values + fvalues),
            (p.source, p.model, "range"),
        )
        rows.append(
            {
                "group": p.group,
                "label": p.label,
                "run": p.run,
                "source": p.source,
                "source_model": p.model,
                "scores": dict(zip([*TRACKS, "LOFO"], [*values, float(np.mean(fvalues))], strict=True)),
                "family_scores": dict(zip(FAMILIES, fvalues, strict=True)),
            }
        )
    return rows


def check_paper_rows(frames: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]], reference: str) -> None:
    """The published baseline rows (``source == "paper"``) must agree across every source table."""
    base_main, base_family = frames[reference]
    for key, (main, family) in frames.items():
        for table, base, col in ((main, base_main, "track"), (family, base_family, "family")):
            left = table[table.source == "paper"].set_index(["model", col]).sort_index()
            right = base[base.source == "paper"].set_index(["model", col]).sort_index()
            _check(left.index.equals(right.index), key)
            np.testing.assert_allclose(
                left[["n", "median_F1", "mean_F1"]], right[["n", "median_F1", "mean_F1"]], rtol=0, atol=1e-12
            )


def render_main_table(
    rows: Sequence[Mapping[str, Any]], headers: Mapping[str, Any], highlight_source: str | None
) -> str:
    """Markdown table of F1 x 100; the column maxima are bolded, as is the highlighted source's label."""
    maxima = {k: max(r["scores"][k] for r in rows) for k in METRICS}
    cols = list(headers["columns"])
    lines = [
        "| " + " | ".join([headers["group"], headers["label"], headers["run"], *cols]) + " |",
        "|---|---|---|" + "---:|" * len(cols),
    ]
    for row in rows:
        numbers = []
        for key in METRICS:
            value = row["scores"][key]
            text = f"{value * 100:.2f}"
            if abs(value - maxima[key]) < 1e-12:
                text = f"**{text}**"
            numbers.append(text)
        label = f"**{row['label']}**" if highlight_source and row["source"] == highlight_source else row["label"]
        lines.append("| " + " | ".join([row["group"], label, row["run"], *numbers]) + " |")
    return "\n".join(lines)


def render_family_table(
    rows: Sequence[Mapping[str, Any]], headers: Mapping[str, Any], label_format: str, group_prefixes: Sequence[str]
) -> str:
    """Markdown table of the nine family median F1 values and LOFO (F1 x 100)."""
    lines = [
        f"| {headers['family_label']} | " + " | ".join(FAMILIES) + " | " + headers["columns"][-1] + " |",
        "|---|" + "---:|" * (len(FAMILIES) + 1),
    ]
    for row in rows:
        label = label_format.format(label=row["label"], run=row["run"])
        if any(row["group"].startswith(prefix) for prefix in group_prefixes):
            label = f"{row['group']} {label}"
        values = [row["family_scores"][f] for f in FAMILIES] + [row["scores"]["LOFO"]]
        lines.append("| " + " | ".join([label, *(f"{v * 100:.2f}" for v in values)]) + " |")
    return "\n".join(lines)


def build(config: TableConfig) -> tuple[list[dict[str, Any]], str, str]:
    """Run every check and return ``(rows, main_table_md, family_table_md)``."""
    frames = read_sources(config.sources)
    rows = build_rows(config.points, frames)
    if config.expect_rows is not None:
        _check(len(rows) == config.expect_rows, f"expected {config.expect_rows} rows, got {len(rows)}")
    _check(len({(r["source"], r["source_model"]) for r in rows}) == len(rows), "duplicate (source, model) points")
    check_paper_rows(frames, config.consistency_reference or next(iter(config.sources)))
    main = render_main_table(rows, config.headers, config.highlight_source)
    family = render_family_table(rows, config.headers, config.family_label_format, config.family_group_prefixes)
    return rows, main, family


def write_outputs(
    rows: Sequence[Mapping[str, Any]], main: str, family: str, out_dir: str | Path, stem: str
) -> list[Path]:
    """Write ``<stem>.json`` (full precision), ``<stem>_main.md`` and ``<stem>_families.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{stem}.json", out / f"{stem}_main.md", out / f"{stem}_families.md"]
    paths[0].write_text(json.dumps(list(rows), ensure_ascii=False, indent=2) + "\n")
    paths[1].write_text(main + "\n")
    paths[2].write_text(family + "\n")
    return paths


def _check(condition: bool, message: object) -> None:
    if not condition:
        raise AssertionError(message)
