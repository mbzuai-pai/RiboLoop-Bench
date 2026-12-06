"""Append measured rows to immutable paper baseline tables."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from riboloop_bench.common.config import load_yaml
from riboloop_bench.common.io import write_csv, write_text_atomic
from riboloop_bench.rnatype.config import CONFIGS

BASELINES = CONFIGS / "baselines"
"""The paper's tables, transcribed (``rna_type_paper.yaml``, ``long_context_paper.yaml``)."""

RNA_TYPE_COLUMNS = ("overall", "functional", "regulatory", "long", "rfam")


def _label(document: Mapping[str, Any]) -> str:
    """Model name, with the inference loop count for looped (RiboLoop) models."""
    k = document["inference_k"]
    return f"{document['model']} (K={k})" if k else str(document["model"])


def _load_yaml(path: str | Path) -> dict[str, Any]:
    value = load_yaml(path)
    if value.get("schema_version") != 1:
        raise ValueError(f"invalid baseline document: {path}")
    return value


def load_rna_type_baselines(path: str | Path) -> dict[str, Any]:
    """Load and validate the paper's RNA-type table."""

    document = _load_yaml(path)
    if tuple(document.get("columns", ())) != RNA_TYPE_COLUMNS:
        raise ValueError("RNA-type baseline columns changed")
    rows = document.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("RNA-type baseline rows are missing")
    for row in rows:
        if len(row.get("accuracy", ())) != 5 or len(row.get("purity", ())) != 5:
            raise ValueError(f"invalid RNA-type baseline row: {row}")
    return document


def _rna_type_measurement_rows(
    documents: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for document in documents:
        metrics = document.get("metrics")
        if not isinstance(metrics, Mapping):
            raise ValueError("RiboLoop RNA-type document has no metrics mapping")
        rows.append(
            {
                "model": _label(document),
                "accuracy": [float(metrics[column]["accuracy"]) for column in RNA_TYPE_COLUMNS],
                "purity": [float(metrics[column]["purity_mean"]) for column in RNA_TYPE_COLUMNS],
                "source": "measured",
            }
        )
    return rows


def write_rna_type_table(
    baseline_path: str | Path,
    measured_documents: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Write Markdown, CSV, and JSON versions of the appended paper table."""

    baseline = load_rna_type_baselines(baseline_path)
    rows = [{**row, "source": "paper"} for row in baseline["rows"]]
    rows.extend(_rna_type_measurement_rows(measured_documents))
    output = Path(output_dir)
    json_path = output / "paper_table.json"
    table = {"source": baseline["source"], "columns": list(RNA_TYPE_COLUMNS), "rows": rows}
    write_text_atomic(json_path, json.dumps(table, indent=2) + "\n")  # unsorted: columns in table order
    csv_path = output / "paper_table.csv"
    csv_rows: list[dict[str, Any]] = []
    for row in rows:
        for metric in ("accuracy", "purity"):
            csv_rows.append(
                {
                    "model": row["model"],
                    "metric": metric,
                    **{column: float(row[metric][index]) for index, column in enumerate(RNA_TYPE_COLUMNS)},
                    "source": row["source"],
                }
            )
    write_csv(csv_path, csv_rows, ["model", "metric", *RNA_TYPE_COLUMNS, "source"])
    markdown_path = output / "paper_table.md"
    lines = [
        "# RNA-Type Representation Benchmark",
        "",
        "Published baseline cells are preserved verbatim from arXiv:2608.22849, Table `tab:rna-type-representation`.",
        "Model rows are frozen, single-run measurements; RiboLoop rows show their inference loop count K.",
        "",
        "| Model | Metric | Overall Biotype | Functional | Regulatory | Long RNA | Rfam | Source |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in csv_rows:
        lines.append(
            "| {model} | {metric} | {overall:.6f} | {functional:.6f} | {regulatory:.6f} | "
            "{long:.6f} | {rfam:.6f} | {source} |".format(**row)
        )
    write_text_atomic(markdown_path, "\n".join(lines) + "\n")
    return markdown_path, csv_path, json_path


def load_long_context_baselines(path: str | Path) -> dict[str, Any]:
    """Load and validate both paper long-context tables."""

    document = _load_yaml(path)
    lengths = document.get("lengths")
    rows = document.get("rows")
    if lengths != [1024, 2048, 4096, 8192, 10240] or not isinstance(rows, list):
        raise ValueError("long-context baseline lengths or rows changed")
    for row in rows:
        for metric in ("delta_cs", "c_cross", "d_distal"):
            if len(row.get(metric, ())) != len(lengths):
                raise ValueError(f"invalid long-context baseline row: {row}")
    return document


def write_long_context_tables(
    baseline_path: str | Path,
    capability_documents: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write a paper-length unsupported table and a separate measured capability table."""

    baseline = load_long_context_baselines(baseline_path)
    output = Path(output_dir)
    paper_path = output / "paper_table.md"
    lines = [
        "# RIBOSPAN Long-Context Paper Tables",
        "",
        "Published cells are preserved from arXiv:2608.22849. Native RiboLoop cannot accept the",
        "paper's complete inputs because 1,024 encoded positions include two boundary tokens.",
        "",
    ]
    lengths = [int(value) for value in baseline["lengths"]]
    for metric, label in (
        ("delta_cs", "Additional Context Separation (higher is better)"),
        ("c_cross", "Cross-region Same-base Similarity (lower is better)"),
        ("d_distal", "Relative-distal Diffusion"),
    ):
        lines.extend(
            [
                f"## {label}",
                "",
                "| Model | Setting | " + " | ".join(f"{length:,} nt" for length in lengths) + " |",
                "|---|---|" + "---:|" * len(lengths),
            ]
        )
        for row in baseline["rows"]:
            values = " | ".join(f"{float(value):.6f}" for value in row[metric])
            lines.append(f"| {row['model']} | {row['setting']} | {values} |")
        for document in capability_documents:
            values = " | ".join("N.A." for _ in lengths)
            lines.append(f"| {_label(document)} | Native; context unsupported | {values} |")
        lines.append("")
    write_text_atomic(paper_path, "\n".join(lines))

    capability_path = output / "native_capability_table.md"
    capability_lines = [
        "# RiboLoop Native Context Capability",
        "",
        "This diagnostic uses the pinned RIBOSPAN pair construction and endpoint functions but is",
        "not a row in the paper's 1,024–10,240-nt table.",
        "",
        "| Model | Length | Pairs | ΔCS ↑ | 95% CI | C_cross ↓ | 95% CI | D_distal | 95% CI |",
        "|---|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for document in capability_documents:
        for row in document["lengths"]:
            capability_lines.append(
                "| {model} (K={k}) | {length} | {n_pairs} | {delta_cs:.6f} | [{delta_cs_ci_low:.6f}, "
                "{delta_cs_ci_high:.6f}] | {c_cross:.6f} | [{c_cross_ci_low:.6f}, {c_cross_ci_high:.6f}] | "
                "{d_distal:.6f} | [{d_distal_ci_low:.6f}, {d_distal_ci_high:.6f}] |".format(
                    model=document["model"], k=document["inference_k"], **row
                )
            )
    write_text_atomic(capability_path, "\n".join(capability_lines) + "\n")
    return paper_path, capability_path
