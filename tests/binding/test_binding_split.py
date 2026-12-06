"""The RNA-ligand splits: the released tables, the grouping rules and the guarantees between partitions."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from riboloop_bench.binding.rna_ligand import (
    CLUSTER_FILE,
    MIN_COVERAGE,
    MIN_IDENTITY,
    PARTITIONS,
    PROTOCOLS,
    RATIOS,
    SPLIT_FILES,
    leakage,
    pair_components,
    read_table,
    release,
    sequence_components,
    split_pairs,
)

DATA = Path(__file__).resolve().parents[2] / "configs" / "binding" / "rna_ligand"
ALL = list(PROTOCOLS)


def hit(query: str, subject: str, identity: float, length: int, query_length: int, subject_length: int) -> dict:
    return {
        "query": query,
        "subject": subject,
        "identity": str(identity),
        "alignment_length": str(length),
        "query_length": str(query_length),
        "subject_length": str(subject_length),
    }


def pair(group: str, ligand: str) -> dict:
    return {"sequence_group": group, "ligand_id": ligand}


def stringify(rows: list[dict]) -> list[dict[str, str]]:
    return [{key: str(value) for key, value in row.items()} for row in rows]


def released(name: str) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """The pairs, the BLAST hits and the released split of one protocol."""
    return read_table(DATA / "pairs.csv"), read_table(DATA / "blast_hits.csv"), read_table(DATA / SPLIT_FILES[name])


def test_the_released_protocol_parameters_are_pinned() -> None:
    assert (MIN_IDENTITY, MIN_COVERAGE) == (30.0, 0.8)
    assert RATIOS == (0.7, 0.1, 0.2)
    assert PROTOCOLS == {"sequence": (True, False), "ligand": (False, True), "sequence_ligand": (True, True)}
    assert SPLIT_FILES == {
        "sequence": "split_sequence_70_10_20.csv",
        "ligand": "split_ligand_70_10_20.csv",
        "sequence_ligand": "split_sequence_ligand_70_10_20.csv",
    }


def test_released_tables_are_reproduced_from_pairs_and_blast_hits() -> None:
    pairs, hits = read_table(DATA / "pairs.csv"), read_table(DATA / "blast_hits.csv")
    clusters, splits = release(pairs, hits)
    assert stringify(clusters) == read_table(DATA / CLUSTER_FILE)
    assert set(splits) == set(PROTOCOLS)
    for name, rows in splits.items():
        assert stringify(rows) == read_table(DATA / SPLIT_FILES[name]), name


@pytest.mark.parametrize("name", ALL)
def test_every_pair_is_in_exactly_one_partition(name: str) -> None:
    pairs, _, split = released(name)
    assert [row["pair_id"] for row in split] == [pair["pair_id"] for pair in pairs]
    assert len({row["pair_id"] for row in split}) == len(pairs)
    assert {row["split"] for row in split} == set(PARTITIONS)


@pytest.mark.parametrize("name", ALL)
def test_partition_sizes_follow_the_ratios(name: str) -> None:
    names = [row["split"] for row in released(name)[2]]
    for part, ratio in zip(PARTITIONS, RATIOS, strict=True):
        assert abs(names.count(part) / len(names) - ratio) < 0.02


@pytest.mark.parametrize("name", ALL)
def test_a_split_keeps_what_its_protocol_holds_together_out_of_different_partitions(name: str) -> None:
    pairs, hits, split = released(name)
    use_sequence, use_ligand = PROTOCOLS[name]
    names = [row["split"] for row in split]
    components = sequence_components(hits, {pair["sequence_group"] for pair in pairs}, MIN_IDENTITY, MIN_COVERAGE)
    keys = [lambda i: split[i]["component"]]
    if use_sequence:
        keys += [lambda i: pairs[i]["sequence_group"], lambda i: components[pairs[i]["sequence_group"]]]
    if use_ligand:
        keys += [lambda i: pairs[i]["ligand_id"]]
    for key in keys:
        owners: dict[str, set[str]] = {}
        for index, part in enumerate(names):
            owners.setdefault(key(index), set()).add(part)
        assert all(len(parts) == 1 for parts in owners.values())
    for counts in leakage(pairs, components, names).values():
        assert (counts["sequence"] == counts["homolog"] == 0) == use_sequence
        assert (counts["ligand"] == 0) == use_ligand


def test_the_single_axis_splits_differ_from_the_combined_one() -> None:
    by_name = {name: [row["split"] for row in released(name)[2]] for name in ALL}
    assert len({tuple(names) for names in by_name.values()}) == len(ALL)


def test_homology_edge_thresholds_are_inclusive_and_use_the_shorter_sequence() -> None:
    def groups(*hits: dict) -> dict[str, str]:
        return sequence_components(list(hits), {"a", "b"}, 30.0, 0.8)

    assert len(set(groups(hit("a", "b", 30.0, 80, 100, 100)).values())) == 1
    assert len(set(groups(hit("a", "b", 29.999, 80, 100, 100)).values())) == 2
    assert len(set(groups(hit("a", "b", 99.0, 79, 100, 100)).values())) == 2
    assert len(set(groups(hit("a", "b", 99.0, 40, 100, 50)).values())) == 1
    assert len(set(groups(hit("a", "a", 100.0, 100, 100, 100)).values())) == 2


def test_pairs_group_transitively_through_homology_and_shared_ligands() -> None:
    pairs = [pair("a", "L1"), pair("b", "L1"), pair("c", "L2"), pair("d", "L3")]
    components = {"a": "a", "b": "c", "c": "c", "d": "d"}
    groups = pair_components(pairs, components)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]
    by_sequence = pair_components(pairs, components, use_ligand=False)
    assert by_sequence[0] != by_sequence[1] and by_sequence[1] == by_sequence[2]
    by_ligand = pair_components(pairs, components, use_sequence=False)
    assert by_ligand[0] == by_ligand[1] and by_ligand[1] != by_ligand[2]


def test_grouping_by_ligand_ignores_identical_sequences_and_needs_some_relation() -> None:
    pairs = [pair("a", "L1"), pair("a", "L2")]
    components = {"a": "a"}
    assert (
        pair_components(pairs, components, use_sequence=False)[0]
        != pair_components(pairs, components, use_sequence=False)[1]
    )
    assert len(set(pair_components(pairs, components, use_ligand=False))) == 1
    with pytest.raises(ValueError, match="sequence, their ligand or both"):
        pair_components(pairs, components, use_sequence=False, use_ligand=False)


def test_split_keeps_components_whole_and_is_deterministic() -> None:
    sizes = [30, 20, 15, 12, 8, 5, 4, 3, 2, 1]
    components = [f"c{i}" for i, size in enumerate(sizes) for _ in range(size)]
    first = split_pairs(components, RATIOS)
    assert first == split_pairs(components, RATIOS)
    for component in set(components):
        assert len({name for name, owner in zip(first, components, strict=True) if owner == component}) == 1
    assert {name: first.count(name) for name in PARTITIONS}["train"] >= 0.6 * len(components)


@pytest.mark.parametrize("ratios", [(0.7, 0.2), (0.5, 0.2, 0.2), (0.7, 0.2, 0.2, 0.1)])
def test_split_rejects_ratios_that_are_not_three_shares_of_one(ratios: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="ratios"):
        split_pairs(["a", "b"], ratios)


ALPHABET = set("ACGUN")


def test_released_pairs_are_well_formed() -> None:
    with open(DATA / "pairs.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len({row["pair_id"] for row in rows}) == len(rows)
    for row in rows:
        assert len(row["sequence"]) == len(row["binding_label"]) == int(row["length"])
        assert set(row["sequence"]) <= ALPHABET and set(row["binding_label"]) <= {"0", "1"}
        assert row["binding_label"].count("1") == int(row["n_binding"]) > 0
        ids = row["pair_id"].split(";")
        assert len(ids) == int(row["n_structures"]) and all(i.endswith("_" + row["ligand_id"]) for i in ids)
        assert row["canonical_smiles"]
    group_of: dict[str, str] = {}
    for row in rows:
        assert group_of.setdefault(row["sequence"], row["sequence_group"]) == row["sequence_group"]
    assert len(set(group_of.values())) == len(group_of)
