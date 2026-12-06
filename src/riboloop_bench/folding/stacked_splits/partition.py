"""Place components into train/valid/test and write the membership table."""

from __future__ import annotations

import csv
from pathlib import Path

from riboloop_bench.folding.stacked_splits.rfam import best_hits, read_clans

MEMBERSHIP_COLUMNS = (
    "key",
    "dataset",
    "orig_partition",
    "component",
    "split",
    "rfam_acc",
    "rfam_id",
    "rfam_evalue",
    "clan",
)


def assign(components: dict[str, list[str]], train_ratio: float, valid_ratio: float) -> dict[str, str]:
    """Give each component whole, largest first, to the partition furthest below its target; return ``{key: split}``.

    ``components`` must be in decreasing size, as ``build_components`` returns them.
    """
    ratios = (train_ratio, valid_ratio, 1.0 - train_ratio - valid_ratio)
    names = ("train_set", "valid_set", "test_set")
    total = sum(len(keys) for keys in components.values())
    assigned = [0, 0, 0]
    split_of: dict[str, str] = {}
    for keys in components.values():
        deficit = [ratio * total - count for ratio, count in zip(ratios, assigned, strict=True)]
        index = deficit.index(max(deficit))
        assigned[index] += len(keys)
        split_of.update(dict.fromkeys(keys, names[index]))
    return split_of


def original_partitions(data_dir: Path) -> dict[str, str]:
    """Return the released partition of every key: bpRNA and PDB-RNA from their split tables, ArchiveII by family."""
    partitions: dict[str, str] = {}
    for dataset in ("bpRNA", "PDB-RNA"):
        with open(data_dir / f"{dataset}_splits.csv", newline="") as handle:
            for row in csv.DictReader(handle):
                partitions[f"{dataset}__{row['id']}"] = row["partition"]
    with open(data_dir / "ArchiveII.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            partitions[f"ArchiveII__{row['id']}"] = "family:" + row["id"].split("_")[0]
    return partitions


def write_membership(
    path: Path,
    components: dict[str, list[str]],
    split_of: dict[str, str],
    *,
    tbl_dir: Path,
    clanin: Path,
    data_dir: Path,
    evalue: float,
) -> int:
    """Write a row per sequence with its component, partition and best Rfam hit below ``evalue``; return the count."""
    hits = best_hits(tbl_dir, evalue)
    clans = read_clans(clanin)
    released = original_partitions(data_dir)
    component_of = {key: name for name, keys in components.items() for key in keys}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(MEMBERSHIP_COLUMNS)
        for key, name in sorted(component_of.items()):
            accession, family, hit_evalue = hits.get(key, ("", "", ""))
            writer.writerow(
                [
                    key,
                    key.split("__")[0],
                    released.get(key, ""),
                    name,
                    split_of.get(key, ""),
                    accession,
                    family,
                    hit_evalue,
                    clans.get(family, ""),
                ]
            )
    return len(component_of)
