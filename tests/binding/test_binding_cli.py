"""The ``riboloop-bench binding`` commands: the released tables are rewritten byte for byte, and the glue around
BLASTN and HARIBOSS runs on small local inputs (no BLAST+, no network)."""

from __future__ import annotations

import csv
import gzip
import os
from pathlib import Path

import pytest

from riboloop_bench.binding import cli
from riboloop_bench.binding.blast import HIT_COLUMNS, read_hits, write_fasta
from riboloop_bench.binding.rna_ligand import CLUSTER_FILE, SPLIT_FILES, read_table
from riboloop_bench.common.io import write_csv

DATA = Path(__file__).resolve().parents[2] / "configs" / "binding" / "rna_ligand"


def test_split_rewrites_the_released_clusters_and_splits_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RIBOLOOP_RNA_LIGAND_DIR", raising=False)
    cli.main(["split", "--output-dir", str(tmp_path)])  # reads the shipped tables
    written = [CLUSTER_FILE, *SPLIT_FILES.values()]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(written)
    for name in written:
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes(), name


@pytest.mark.parametrize(
    "argv", [["split"], ["blast"], ["build-pairs", "--hariboss", "h", "--compounds", "c", "--structures", "s"]]
)
def test_every_command_needs_an_output_dir(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 2 and "--output-dir" in capsys.readouterr().err


def test_blast_input_and_output_round_trip_the_released_hits(tmp_path: Path) -> None:
    fasta = tmp_path / "seqs.fasta"
    assert write_fasta(read_table(DATA / "pairs.csv"), fasta) == 252
    records = fasta.read_text().split("\n")
    assert records[0] == ">0" and "U" not in "".join(records[1::2])
    tabular = tmp_path / "hits.tsv"
    lines = ["\t".join(row.values()) for row in read_table(DATA / "blast_hits.csv")]
    tabular.write_text("\n".join(["7\t7\t100.000\t50\t50\t50\t1e-20\t99.0", *lines]) + "\n")
    write_csv(tmp_path / "blast_hits.csv", read_hits(tabular), HIT_COLUMNS)
    assert (tmp_path / "blast_hits.csv").read_bytes() == (DATA / "blast_hits.csv").read_bytes()
    tabular.write_text("10\t2\t90\t5\t5\t5\t1\t1\n2\t10\t90\t5\t5\t5\t1\t1\n2\t3\t90\t5\t5\t5\t1\t1\n")
    assert [(row["query"], row["subject"]) for row in read_hits(tabular)] == [("2", "3"), ("2", "10"), ("10", "2")]


CIF = """data_1ABC
#
_entity_poly.entity_id 1
_entity_poly.type polyribonucleotide
_entity_poly.pdbx_seq_one_letter_code_can ACGU
#
loop_
_pdbx_poly_seq_scheme.entity_id
_pdbx_poly_seq_scheme.seq_id
_pdbx_poly_seq_scheme.mon_id
_pdbx_poly_seq_scheme.pdb_seq_num
_pdbx_poly_seq_scheme.pdb_mon_id
_pdbx_poly_seq_scheme.pdb_strand_id
_pdbx_poly_seq_scheme.pdb_ins_code
1 1 A 10 A A .
1 2 C 11 C A .
1 3 G 12 G A .
1 4 U 13 U A .
#
"""


def table(path: Path, rows: list[dict[str, str]]) -> Path:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_build_pairs_writes_the_pair_and_sequence_tables_from_cached_structures(tmp_path: Path) -> None:
    hariboss, structures, out = tmp_path / "HARIBOSS-data", tmp_path / "mmcif", tmp_path / "out"
    hariboss.mkdir()
    structures.mkdir()
    with gzip.open(structures / "1abc.cif.gz", "wt") as handle:
        handle.write(CIF)
    table(hariboss / "hariboss_df.csv", [
        {"pdb": "1abc", "composition_label": "RNA", "RNA_chain_sequences": "{'A/A': 'ACGU'}"},
        {"pdb": "2xyz", "composition_label": "RNA/protein", "RNA_chain_sequences": "{'A/A': 'ACGU'}"},
    ])  # fmt: skip
    table(hariboss / "hariboss_lig_df.csv", [
        {"pdb": "1abc", "lig_id": "LIG_.:Z/101:A", "lig_3id": "LIG", "RNA_chains": "['A/A']",
         "RNA_chains_seq": "{'A/A': 'ACGU'}", "pocket_residues_idx": "{'A/A': '[11, 13]'}",
         "pocket_residues": "{'A/A': 'CU'}"},
    ])  # fmt: skip
    compounds = table(tmp_path / "compounds.csv", [{"id": "LIG", "canonical_smiles": "CC", "iupac_name": "x"}])
    cli.main(["build-pairs", "--hariboss", str(hariboss), "--compounds", str(compounds)]
             + ["--structures", str(structures), "--output-dir", str(out)])  # fmt: skip
    assert read_table(out / "pairs.csv") == [
        {"pair_id": "1abc_LIG", "sequence_group": "0", "sequence": "ACGU", "length": "4", "ligand_id": "LIG",
         "canonical_smiles": "CC", "ligand_name": "x", "binding_label": "0101", "n_binding": "2", "n_structures": "1"}
    ]  # fmt: skip
    assert read_table(out / "sequences.csv") == [
        {"sequence_group": "0", "sequence": "ACGU", "length": "4", "binding_label": "0101", "n_binding": "2",
         "n_pairs": "1", "ligand_ids": "LIG"}
    ]  # fmt: skip


def test_blast_runs_blast_plus_and_writes_the_hits_without_self_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "makeblastdb").write_text("#!/bin/sh\nexit 0\n")
    (tools / "blastn").write_text(
        "#!/bin/sh\nprintf '1\\t1\\t100\\t3\\t3\\t3\\t0\\t9\\n1\\t0\\t90.0\\t3\\t3\\t4\\t1e-5\\t8\\n'\n"
    )
    for tool in tools.iterdir():
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    out = tmp_path / "out"
    cli.main(["blast", "--data-dir", str(DATA), "--output-dir", str(out), "--threads", "1"])
    assert [path.name for path in out.iterdir()] == ["blast_hits.csv"]
    assert read_table(out / "blast_hits.csv") == [
        dict(zip(HIT_COLUMNS, ["1", "0", "90.0", "3", "3", "4", "1e-5", "8"], strict=True))
    ]
