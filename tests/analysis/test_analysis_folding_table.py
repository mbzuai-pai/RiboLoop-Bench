"""Cross-model folding table builder on tiny fake summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from riboloop_bench.analysis.folding_table import (
    COUNTS,
    FAMILIES,
    FAMILY_COUNTS,
    TRACKS,
    build,
    load_config,
    write_outputs,
)
from riboloop_bench.folding.config import FAMILY_LEADERBOARD, LEADERBOARD


def _summary(path: Path, models: dict[str, float], paper_shift: float = 0.0, legacy: bool = False) -> None:
    path.mkdir(parents=True)
    main, fam = [], []
    for model, base in {**models, "RNA-FM": 0.3}.items():
        source = "paper" if model == "RNA-FM" else "this run"
        shift = paper_shift if source == "paper" else 0.0
        for i, track in enumerate(TRACKS):
            v = base + i / 100 + shift
            main.append(
                {"track": track, "model": model, "n": COUNTS[track], "median_F1": v, "mean_F1": v, "source": source}
            )
        for i, family in enumerate(FAMILIES):
            v = base / 2 + i / 100 + shift
            fam.append(
                {
                    "family": family,
                    "model": model,
                    "n": FAMILY_COUNTS[family],
                    "median_F1": v,
                    "mean_F1": v,
                    "source": source,
                }
            )
    names = {LEADERBOARD: LEADERBOARD, FAMILY_LEADERBOARD: FAMILY_LEADERBOARD}
    pd.DataFrame(main).to_csv(path / names[LEADERBOARD], index=False)
    pd.DataFrame(fam).to_csv(path / names[FAMILY_LEADERBOARD], index=False)


def _config(tmp_path: Path, paper_shift: float = 0.0) -> Path:
    _summary(tmp_path / "a" / "summary", {"Model-A": 0.6})
    _summary(tmp_path / "b" / "summary", {"Model-B": 0.7}, paper_shift, legacy=True)
    config = tmp_path / "table.yaml"
    config.write_text(
        "sources: {a: a/summary, b: b/summary}\nconsistency_reference: a\nhighlight_source: b\nexpect_rows: 3\n"
        "family_group_prefixes: [Ours]\n"
        "points:\n"
        "  - {group: Paper, label: RNA-FM, run: published, source: a, model: RNA-FM}\n"
        "  - {group: Ours, label: A, run: seed42, source: a, model: Model-A}\n"
        "  - {group: Ours, label: B, run: seed42, source: b, model: Model-B}\n"
    )
    return config


def test_build_rows_and_tables(tmp_path: Path) -> None:
    rows, main, family = build(load_config(_config(tmp_path)))
    assert [r["label"] for r in rows] == ["RNA-FM", "A", "B"]
    b = rows[2]
    assert b["scores"]["ArchiveII-kfold"] == pytest.approx(0.7)
    assert b["scores"]["LOFO"] == pytest.approx(0.35 + 0.04)  # mean of 0.35 + i/100, i = 0..8
    lines = main.splitlines()
    assert lines[0] == "| Group | Model / readout | Run | ArchiveII | bpRNA TS0 | bpRNA-new | PDB-RNA | LOFO macro |"
    assert lines[-1] == "| Ours | **B** | seed42 | **70.00** | **71.00** | **72.00** | **73.00** | **39.00** |"
    assert family.splitlines()[-1].startswith("| Ours B (seed42) | 35.00 |")
    paths = write_outputs(rows, main, family, tmp_path / "out", "table")
    assert [p.name for p in paths] == ["table.json", "table_main.md", "table_families.md"]


def test_paper_rows_must_agree_across_sources(tmp_path: Path) -> None:
    with pytest.raises(AssertionError):
        build(load_config(_config(tmp_path, paper_shift=1e-6)))


def test_expected_row_count_is_enforced(tmp_path: Path) -> None:
    config = load_config(_config(tmp_path))
    config.expect_rows = 4
    with pytest.raises(AssertionError):
        build(config)
