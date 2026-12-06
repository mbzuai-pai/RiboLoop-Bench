"""Building the RNA-ligand pairs from HARIBOSS: mmCIF reading, placing pocket residues, merging."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from riboloop_bench.binding.hariboss import (
    MappingStats,
    PocketDroppedError,
    build_pairs,
    entity_sequences,
    find_chain,
    in_scope,
    pocket_label,
    read_loop,
    resolve_letters,
    sequence_table,
)


def write_cif(path: Path, text: str) -> Path:
    with gzip.open(path, "wt") as handle:
        handle.write(text)
    return path


def scheme(
    chain: str, numbers: list[str], mons: list[str] | None = None, unobserved: tuple[int, ...] = ()
) -> list[dict]:
    """The ``_pdbx_poly_seq_scheme`` rows of one chain, positions numbered from 1."""
    mons = mons or ["A"] * len(numbers)
    return [
        {
            "pdb_strand_id": chain,
            "seq_id": str(i),
            "entity_id": "1",
            "mon_id": mon,
            "pdb_seq_num": number,
            "pdb_ins_code": ".",
            "pdb_mon_id": "?" if i in unobserved else mon,
        }
        for i, (number, mon) in enumerate(zip(numbers, mons, strict=True), 1)
    ]


def pocket(
    pdb: str, ligand: str, chains: dict[str, str], numbers: dict[str, list[int]], letters: dict[str, str]
) -> dict:
    """One row of ``hariboss_lig_df.csv``, with the cells written the way HARIBOSS writes them."""
    return {
        "pdb": pdb,
        "lig_id": f"{ligand}_.:Z/101:A",
        "lig_3id": ligand,
        "RNA_chains": repr(list(chains)),
        "RNA_chains_seq": repr(chains),
        "pocket_residues_idx": repr({c: str(n) for c, n in numbers.items()}),
        "pocket_residues": repr(letters),
    }


def test_read_loop_follows_the_cif_quoting_rules(tmp_path: Path) -> None:
    path = write_cif(
        tmp_path / "a.cif.gz",
        'data_x\n#\nloop_\n_chem_comp.id\n_chem_comp.name\nGTP "GUANOSINE-5\'-TRIPHOSPHATE"\n'
        "O5P O5'\nA23\n;ADENOSINE-5'-PHOSPHATE\n 2',3'-CYCLIC PHOSPHATE\n;\nHOH 'WATER'\n#\n_other.x 1\n",
    )
    rows = read_loop(path, "_chem_comp")
    assert [row["id"] for row in rows] == ["GTP", "O5P", "A23", "HOH"]
    assert [row["name"] for row in rows][:2] == ["GUANOSINE-5'-TRIPHOSPHATE", "O5'"]
    assert rows[2]["name"] == "ADENOSINE-5'-PHOSPHATE\n 2',3'-CYCLIC PHOSPHATE"
    assert rows[3]["name"] == "WATER"


def test_entity_sequences_reads_the_loop_and_the_key_value_layout(tmp_path: Path) -> None:
    loop = write_cif(
        tmp_path / "loop.cif.gz",
        "data_x\n#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
        "1 polyribonucleotide GGAC\n2 polyribonucleotide\n;UUUU\nAAAA\n;\n#\n",
    )
    assert entity_sequences(loop) == {"1": "GGAC", "2": "UUUUAAAA"}
    single = write_cif(
        tmp_path / "single.cif.gz",
        "data_x\n#\n_entity_poly.entity_id 1\n_entity_poly.type polyribonucleotide\n"
        "_entity_poly.pdbx_seq_one_letter_code_can\n;GGAC\nUUAA\n;\n_entity_poly.pdbx_strand_id A\n#\n",
    )
    assert entity_sequences(single) == {"1": "GGACUUAA"}
    assert entity_sequences(write_cif(tmp_path / "none.cif.gz", "data_x\n#\n_cell.length_a 1\n")) == {}


def test_find_chain_takes_the_author_id_and_drops_a_trailing_x_only_when_the_lengths_need_it() -> None:
    rows = scheme("R", ["1", "2", "3"]) + scheme("B", ["1", "2"])
    assert find_chain(rows, "E/R", "AAA") == ("AAA", scheme("R", ["1", "2", "3"]))
    trimmed = find_chain(rows, "E/R", "AAAX")
    assert trimmed is not None and trimmed[0] == "AAA"
    real = find_chain(scheme("R", ["1", "2", "3"], ["A", "A", "G"]), "R/R", "AAX")
    assert real is not None and real[0] == "AAX"
    assert find_chain(rows, "E/R", "AA") is None


def test_unobserved_positions_do_not_count_toward_the_chain_length() -> None:
    rows = scheme("A", ["1", "2", "3", "4"], unobserved=(1,))
    assert find_chain(rows, "A/A", "AAA") is not None
    assert find_chain(rows, "A/A", "AAAA") is None


def test_x_becomes_the_parent_letter_else_n_and_given_letters_are_kept() -> None:
    rows = scheme("A", ["1", "2", "3", "4", "5"], ["GTP", "LCC", "C", "23G", "N"])
    canonical = {"1": "GNCXN"}
    assert resolve_letters("XCCXN", rows, canonical) == "GCCNN"
    assert resolve_letters("XCCXN", rows, {}) == "NCCNN"
    assert resolve_letters("XCCXN", rows, {"1": "TNCAN"}) == "NCCAN"


def test_a_pocket_marks_the_positions_of_its_residue_numbers() -> None:
    rows = scheme("A", ["10", "11", "12", "13"], ["A", "C", "G", "U"])
    stats = MappingStats()
    sequence, marked = pocket_label(
        pocket("1abc", "LIG", {"A/A": "ACGU"}, {"A/A": [11, 13]}, {"A/A": "CU"}), rows, {}, stats
    )
    assert (sequence, marked) == ("ACGU", {1, 3})
    assert (stats.checked, stats.agreed, stats.skipped) == (2, 2, 0)


def test_a_number_outside_the_polymer_is_skipped_but_an_empty_pocket_is_dropped() -> None:
    rows = scheme("A", ["1", "2", "3"], ["A", "C", "G"])
    stats = MappingStats()
    _, marked = pocket_label(pocket("1abc", "L", {"A/A": "ACG"}, {"A/A": [2, 101]}, {"A/A": "CX"}), rows, {}, stats)
    assert marked == {1} and stats.skipped == 1
    with pytest.raises(PocketDroppedError, match="no pocket residue"):
        pocket_label(pocket("1abc", "L", {"A/A": "ACG"}, {"A/A": [101]}, {"A/A": "X"}), rows, {}, MappingStats())


def test_an_insertion_code_number_is_settled_by_the_letter_or_the_pocket_is_dropped() -> None:
    def chain(mons: list[str]) -> list[dict]:
        rows = scheme("A", ["46", "47", "47", "47", "48"], mons)
        rows[2]["pdb_ins_code"], rows[3]["pdb_ins_code"] = "A", "B"
        return rows

    def place(mons: list[str], letter: str):
        return pocket_label(
            pocket("1abc", "L", {"A/A": "".join(mons)}, {"A/A": [47]}, {"A/A": letter}), chain(mons), {}, stats
        )

    stats = MappingStats()
    assert place(["A", "A", "C", "G", "U"], "G")[1] == {3} and stats.resolved == 1
    with pytest.raises(PocketDroppedError, match="several positions"):
        place(["A", "A", "C", "G", "U"], "U")
    with pytest.raises(PocketDroppedError, match="several positions"):
        place(["A", "A", "C", "C", "U"], "C")


def test_a_ligand_touching_two_identical_chains_gives_the_union() -> None:
    rows = scheme("A", ["1", "2", "3"], ["A", "C", "G"]) + scheme("B", ["1", "2", "3"], ["A", "C", "G"])
    chains = {"A/A": "ACG", "B/B": "ACG"}
    _, marked = pocket_label(
        pocket("1abc", "L", chains, {"A/A": [1], "B/B": [3]}, {"A/A": "A", "B/B": "G"}), rows, {}, MappingStats()
    )
    assert marked == {0, 2}
    other = scheme("B", ["1", "2"], ["A", "C"])
    with pytest.raises(PocketDroppedError, match="differ in sequence"):
        pocket_label(
            pocket("1abc", "L", {"A/A": "ACG", "B/B": "AC"}, {"A/A": [1], "B/B": [1]}, {"A/A": "A", "B/B": "A"}),
            scheme("A", ["1", "2", "3"], ["A", "C", "G"]) + other,
            {},
            MappingStats(),
        )


def test_pairs_merge_by_sequence_and_ligand_and_a_5_prime_gtp_joins_its_plain_sequence() -> None:
    plain = scheme("A", ["1", "2", "3"], ["G", "C", "U"])
    capped = scheme("A", ["1", "2", "3"], ["GTP", "C", "U"])
    schemes = {"1aaa": plain, "2bbb": capped, "3ccc": plain}
    canonical = {"1aaa": {"1": "GCU"}, "2bbb": {"1": "GCU"}, "3ccc": {"1": "GCU"}}
    pockets = [
        pocket("1aaa", "LIG", {"A/A": "GCU"}, {"A/A": [1]}, {"A/A": "G"}),
        pocket("2bbb", "LIG", {"A/A": "XCU"}, {"A/A": [3]}, {"A/A": "U"}),
        pocket("3ccc", "OTH", {"A/A": "GCU"}, {"A/A": [2]}, {"A/A": "C"}),
    ]
    pairs, dropped, stats = build_pairs(
        pockets, {"LIG": {"canonical_smiles": "CC", "iupac_name": "x"}}, schemes, canonical
    )
    assert dropped == [] and stats.checked == stats.agreed == 3
    by_id = {row["pair_id"]: row for row in pairs}
    assert set(by_id) == {"1aaa_LIG;2bbb_LIG", "3ccc_OTH"}
    merged = by_id["1aaa_LIG;2bbb_LIG"]
    assert (merged["sequence"], merged["binding_label"], merged["n_structures"]) == ("GCU", "101", 2)
    assert merged["canonical_smiles"] == "CC" and by_id["3ccc_OTH"]["canonical_smiles"] == ""
    assert merged["sequence_group"] == by_id["3ccc_OTH"]["sequence_group"] == 0


def test_a_dropped_pocket_is_reported_and_leaves_the_others_alone() -> None:
    schemes = {"1aaa": scheme("A", ["1", "2"], ["A", "C"])}
    good = pocket("1aaa", "LIG", {"A/A": "AC"}, {"A/A": [1]}, {"A/A": "A"})
    bad = pocket("1aaa", "BAD", {"A/A": "ACGU"}, {"A/A": [1]}, {"A/A": "A"})
    pairs, dropped, _ = build_pairs([good, bad], {}, schemes, {"1aaa": {}})
    assert [row["pair_id"] for row in pairs] == ["1aaa_LIG"]
    assert dropped[0][:2] == ("1aaa", "BAD_.:Z/101:A") and "no author chain" in dropped[0][2]


def test_the_sequence_table_unions_the_labels_of_all_ligands_of_a_sequence() -> None:
    pairs = [
        {"pair_id": "1_A", "sequence_group": 0, "sequence": "ACG", "ligand_id": "A", "binding_label": "100"},
        {"pair_id": "2_B", "sequence_group": 0, "sequence": "ACG", "ligand_id": "B", "binding_label": "001"},
        {"pair_id": "3_A", "sequence_group": 1, "sequence": "UU", "ligand_id": "A", "binding_label": "01"},
    ]
    rows = sequence_table(pairs)
    assert [(r["sequence_group"], r["binding_label"], r["n_pairs"], r["ligand_ids"]) for r in rows] == [
        (0, "101", 2, "A;B"),
        (1, "01", 1, "A"),
    ]


def test_scope_is_pure_rna_with_one_distinct_sequence() -> None:
    def entry(label: str, sequences: dict[str, str]) -> dict[str, str]:
        return {"composition_label": label, "RNA_chain_sequences": repr(sequences)}

    assert in_scope(entry("RNA", {"A/A": "ACG"}))
    assert in_scope(entry("RNA", {"A/A": "ACG", "B/B": "ACG"}))
    assert not in_scope(entry("RNA", {"A/A": "ACG", "B/B": "ACU"}))
    assert not in_scope(entry("RNA/protein", {"A/A": "ACG"}))
    assert not in_scope(entry("RNA/DNA", {"A/A": "ACG"}))
