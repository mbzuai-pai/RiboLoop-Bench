"""Join the clan and motif levels into the split table and check it; the table has a row per sequence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from riboloop_bench.folding.stacked_splits.constants import (
    COMPONENT_LEVELS,
    FOLDING_TABLES,
    LEAKAGE_COLUMNS,
    LEVELS,
    PARTITIONS,
)


def read_levels(levels_root: Path) -> dict[str, pd.DataFrame]:
    """Read ``<levels_root>/<level>/membership.tsv`` for every level, keeping empty fields as ``""``."""
    return {
        level: pd.read_csv(levels_root / level / "membership.tsv", sep="\t", dtype=str, keep_default_na=False)
        for level in LEVELS
    }


def read_summary(levels_root: Path) -> dict[str, Any]:
    """Read the recorded partition sizes and leakage yardsticks (``summary.json``)."""
    summary: dict[str, Any] = json.loads((levels_root / "summary.json").read_text())
    return summary


def read_held_out_groups(levels_root: Path) -> pd.DataFrame:
    """Return the Motif Atlas groups held out of train at the ``motif`` level, one per row."""
    lines = (levels_root / "motif" / "held_out_groups.txt").read_text().split()
    return pd.DataFrame({"motif_group": sorted(lines)})


def folding_lengths(data_dir: Path) -> pd.DataFrame:
    """Return ``key``, ``dataset``, ``id`` and ``length`` of every sequence in the released Folding tables."""
    frames = []
    for name in FOLDING_TABLES:
        table = pd.read_csv(data_dir / f"{name}.csv", dtype=str, keep_default_na=False, usecols=["id", "sequence"])
        frames.append(
            pd.DataFrame(
                {
                    "key": name + "__" + table["id"],
                    "dataset": name,
                    "id": table["id"],
                    "length": table["sequence"].str.len(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_table(levels: dict[str, pd.DataFrame], data_dir: Path) -> pd.DataFrame:
    """Join the level tables into one table with a row per sequence.

    Raises ``ValueError`` if a level lists other sequences than ``clan``, or the keys are not those of the released
    Folding tables.
    """
    base = levels["clan"]
    for level in LEVELS:
        if list(levels[level]["key"]) != list(base["key"]):
            raise ValueError(f"The {level} level does not list the same sequences, in the same order, as clan")
        for column in ("dataset", "orig_partition", "rfam_acc", "rfam_id", "rfam_evalue", "clan"):
            if list(levels[level][column]) != list(base[column]):
                raise ValueError(f"The {level} level disagrees with clan on {column}")

    table = pd.DataFrame(
        {
            "key": base["key"],
            "dataset": base["dataset"],
            "released_partition": base["orig_partition"],
            "rfam_acc": base["rfam_acc"],
            "rfam_id": base["rfam_id"],
            "rfam_evalue": base["rfam_evalue"],
            "clan": base["clan"],
        }
    )
    for level in LEVELS:
        table[f"{level}_split"] = levels[level]["split"].map(PARTITIONS)
    for level in COMPONENT_LEVELS:
        table[f"{level}_component"] = levels[level]["component"]

    lengths = folding_lengths(data_dir)
    if set(table["key"]) != set(lengths["key"]) or not lengths["key"].is_unique or not table["key"].is_unique:
        raise ValueError("The split keys are not exactly the sequences of the released Folding tables")
    table = table.merge(lengths.drop(columns="dataset"), on="key", validate="one_to_one")
    columns = [
        "key",
        "dataset",
        "id",
        "length",
        "released_partition",
        "rfam_acc",
        "rfam_id",
        "rfam_evalue",
        "clan",
        *(f"{level}_split" for level in LEVELS),
        *(f"{level}_component" for level in COMPONENT_LEVELS),
    ]
    return table[columns]


def build_leakage(summary: dict[str, Any]) -> pd.DataFrame:
    """Return the recorded leakage yardsticks as one row per level and held-in partition (``test``, ``valid``)."""
    rows = []
    for level in LEVELS:
        for partition, values in summary["results"][level].items():
            rows.append(
                {"level": level, "partition": partition, "n": values["n"]}
                | {column: values[name] for name, column in LEAKAGE_COLUMNS.items()}
            )
    return pd.DataFrame(rows)


def check_table(table: pd.DataFrame, summary: dict[str, Any]) -> None:
    """Check partition sizes against the summary, that no component spans partitions, that no family or clan of valid
    or test is also in train or valid, and that ``motif`` equals ``clan`` except for dropped rows. Raises
    ``ValueError``.
    """
    if not (table["key"] == table["dataset"] + "__" + table["id"]).all():
        raise ValueError("Keys must be equal to <dataset>__<id>")
    for level in LEVELS:
        expected = {PARTITIONS[name]: size for name, size in summary["sizes"][level].items()}
        expected["dropped"] = len(table) - sum(expected.values())
        counts = {name: int((table[f"{level}_split"] == name).sum()) for name in expected}
        if counts != expected:
            raise ValueError(f"The {level} level has partition sizes {counts}, expected {expected}")
        kept = table[table[f"{level}_split"] != "dropped"]
        if (kept.groupby("clan_component")[f"{level}_split"].nunique() > 1).any():
            raise ValueError(f"The {level} level has components that span partitions")
        for column in ("rfam_id", "clan"):
            values = {
                name: set(kept.loc[kept[f"{level}_split"] == name, column]) - {""}
                for name in ("train", "valid", "test")
            }
            for partition, reference in (("valid", values["train"]), ("test", values["train"] | values["valid"])):
                if values[partition] & reference:
                    raise ValueError(f"The {level} level shares {column} values of {partition} with train or valid")
    clan, motif = table["clan_split"], table["motif_split"]
    is_kept = motif != "dropped"
    if not (clan[is_kept] == motif[is_kept]).all() or not clan[~is_kept].isin(["train", "valid"]).all():
        raise ValueError("The motif level must equal the clan level except for dropped train and valid rows")
