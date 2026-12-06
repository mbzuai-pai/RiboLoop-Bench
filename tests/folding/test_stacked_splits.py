"""``riboloop-bench splits``: the steps that run external programs, pool, rescan-list and the pooled embeddings."""

from __future__ import annotations

import csv
import json
import os
import stat
from pathlib import Path

import pytest

from riboloop_bench.folding.stacked_splits import cli
from riboloop_bench.folding.stacked_splits.protocol import DEFAULT_CONFIG

FAKE_TOOL = """#!/bin/sh
echo "$(basename "$0") $*" >> "$TOOL_LOG"
case "$(basename "$0")" in
  blastn) printf 'a\\tb\\t99\\t10\\t10\\t10\\t1e-5\\t20\\n' ;;
  mmseqs) printf 'a\\tb\\t0.9\\t10\\t10\\t10\\t1.0\\t1.0\\t1e-5\\t20\\n' > "$4" ;;
  perl) name=$(basename "$2" .bpseq); [ "$name" = bad ] && { echo "cannot parse $name" >&2; exit 2; }; : > "$name.st" ;;
esac
"""


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand-ins for cmscan, makeblastdb, blastn, mmseqs and perl that log their arguments; returns the log."""
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in ("cmscan", "makeblastdb", "blastn", "mmseqs", "perl"):
        tool = folder / name
        tool.write_text(FAKE_TOOL)
        tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "tools.log"
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TOOL_LOG", str(log))
    monkeypatch.chdir(tmp_path)
    return log


def test_scan_rfam_writes_the_output_and_table_of_a_chunk(tools: Path) -> None:
    cli.main(["scan-rfam", "--cm", "Rfam.cm", "--fasta", "in/chunk_03.fasta", "--output-dir", "scans"])
    cli.main(
        ["scan-rfam", "--cm", "Rfam.cm", "--fasta", "nohits.fasta", "--output-dir", "scans", "--threads", "16", "--max"]
    )
    assert tools.read_text().splitlines() == [
        "cmscan --cpu 4 -o scans/chunk_03.o --tblout scans/chunk_03.tbl Rfam.cm in/chunk_03.fasta",
        "cmscan --max --cpu 16 -o scans/nohits.o --tblout scans/nohits.tbl Rfam.cm nohits.fasta",
    ]


def test_blast_uses_the_recipe_thresholds(tools: Path) -> None:
    cli.main(["blast", "--fasta", "all.fasta", "--output-dir", "blast"])
    columns = "qseqid sseqid pident length qlen slen evalue bitscore"
    assert tools.read_text().splitlines() == [
        "makeblastdb -in all.fasta -dbtype nucl -out blast/all",
        "blastn -task blastn -query all.fasta -db blast/all -evalue 0.001 -strand plus -max_target_seqs 500 "
        f"-num_threads 4 -outfmt 6 {columns}",
    ]
    assert Path("blast/all_vs_all.tsv").read_text().startswith("a\tb\t99")


def test_mmseqs_searches_the_distinct_sequences_with_the_recipe_settings(tools: Path) -> None:
    Path("pool").mkdir()
    Path("pool/all.fasta").write_text(">a1\nACGU\n>a2\nACGT\n>b\nGGGG\n")
    cli.main(["mmseqs", "--pool-dir", "pool", "--output-dir", "out"])
    assert Path("out/distinct.fa").read_text() == ">a1\nACGT\n>b\nGGGG\n"
    columns = "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits"
    assert tools.read_text().splitlines() == [
        "mmseqs easy-search out/distinct.fa out/distinct.fa out/mmseqs_hits.tsv out/tmp --search-type 3 -s 7.5 "
        "--min-seq-id 0 --cov-mode 0 -c 0 -e 10000 -k 4 --max-seqs 10000 --threads 8 "
        f"--format-output {columns}"
    ]
    assert Path("out/mmseqs_hits.tsv").read_text().startswith("a\tb\t0.9")


def test_split_keeps_linked_sequences_in_one_partition(tmp_path: Path) -> None:
    data, pool, tbl = tmp_path / "data", tmp_path / "pool", tmp_path / "tbl"
    for folder in (data, pool, tbl):
        folder.mkdir()
    keys = [f"ArchiveII__s{index}" for index in range(10)]
    (pool / "all.fasta").write_text(
        "".join(f">{key}\n{'ACGU'[index % 4] * (6 + index)}\n" for index, key in enumerate(keys))
    )
    (data / "ArchiveII.csv").write_text("id\n" + "".join(f"s{index}\n" for index in range(10)))
    for name in ("bpRNA", "PDB-RNA"):
        (data / f"{name}_splits.csv").write_text("id,partition\n")
    (tmp_path / "hits.tsv").write_text(f"{keys[0]}\t{keys[1]}\t0.9\t10\t10\t10\t1.0\t1.0\t1e-5\t20\n")
    (tmp_path / "blast.tsv").write_text(f"{keys[2]}\t{keys[3]}\t80\t6\t10\t12\t1e-5\t20\n")
    row = "{name} {acc} {query} - cm 1 2 1 2 + - 1 0.5 0.0 50 1e-9 ! x\n"
    (tbl / "c.tbl").write_text(
        row.format(name="famA", acc="RF1", query=keys[4]) + row.format(name="famA", acc="RF1", query=keys[5])
    )
    (tmp_path / "clanin").write_text("")
    (tmp_path / "links.tsv").write_text(f"{keys[6]}\t{keys[7]}\n")
    cli.main(
        [
            "split", "--pool-dir", str(pool), "--data-dir", str(data), "--tbl-dir", str(tbl),
            "--blast", str(tmp_path / "blast.tsv"), "--mmseqs-hits", str(tmp_path / "hits.tsv"),
            "--clanin", str(tmp_path / "clanin"), "--links", str(tmp_path / "links.tsv"),
            "--output-dir", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    with open(tmp_path / "out" / "clan" / "membership.tsv", newline="") as handle:
        rows = {row["key"]: row for row in csv.DictReader(handle, delimiter="\t")}
    assert len(rows) == 10
    for first, second in ((0, 1), (2, 3), (4, 5), (6, 7)):
        assert rows[keys[first]]["split"] == rows[keys[second]]["split"]
        assert rows[keys[first]]["component"] == rows[keys[second]]["component"]
    assert {row["split"] for row in rows.values()} == {"train_set", "valid_set", "test_set"}


def test_bprna_runs_every_structure_and_fails_after_all_ran(tools: Path) -> None:
    (Path("bpseq") / "nested").mkdir(parents=True)
    for name in ("a", "b", "nested/c"):
        Path(f"bpseq/{name}.bpseq").write_text("1 A 0\n")
    cli.main(["bprna", "--bprna", "bpRNA.pl", "--bpseq-dir", "bpseq", "--output-dir", "st", "--jobs", "2"])
    assert sorted(path.name for path in Path("st").iterdir()) == ["a.st", "b.st", "c.st"]

    Path("bpseq/bad.bpseq").write_text("1 A 0\n")
    with pytest.raises(RuntimeError, match="failed on 1 of 4"):
        cli.main(["bprna", "--bprna", "bpRNA.pl", "--bpseq-dir", "bpseq", "--output-dir", "st2"])
    assert sorted(path.name for path in Path("st2").iterdir()) == ["a.st", "b.st", "c.st"]
    assert Path("st2.errors.log").read_text() == "cannot parse bad\n"


def test_pool_writes_the_inputs_of_the_split_pipeline(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for name in ("ArchiveII", "bpRNA", "PDB-RNA"):
        (data / f"{name}.csv").write_text(f'id,sequence,base_pairs\n{name}1,acgt,"[[1, 4]]"\n')
    cli.main(["pool", "--data-dir", str(data), "--output-dir", str(tmp_path / "pool")])
    assert (tmp_path / "pool" / "all.fasta").read_text().splitlines()[:2] == [">ArchiveII__ArchiveII1", "ACGU"]
    assert len(list((tmp_path / "pool" / "chunks").glob("chunk_*.fasta"))) == 16

    # Every step takes --config; with no cmscan hits yet, every pooled sequence is rescanned.
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(DEFAULT_CONFIG.read_text().replace("cmscan_chunks: 16", "cmscan_chunks: 2"))
    cli.main(["pool", "--data-dir", str(data), "--output-dir", str(tmp_path / "pool2"), "--config", str(recipe)])
    assert len(list((tmp_path / "pool2" / "chunks").glob("chunk_*.fasta"))) == 2
    (tmp_path / "tables").mkdir()
    pool, tables, nohits = (str(tmp_path / name) for name in ("pool", "tables", "nohits.fasta"))
    cli.main(["rescan-list", "--pool-dir", pool, "--tbl-dir", tables, "--output", nohits])
    assert Path(nohits).read_text().count(">") == 3


def test_table_joins_the_levels_and_refuses_inconsistent_sizes(tmp_path: Path) -> None:
    import pandas as pd

    from riboloop_bench.folding.stacked_splits.constants import LEVELS

    data, levels = tmp_path / "data", tmp_path / "levels"
    data.mkdir()
    rows = {
        "ArchiveII": ("a", "ACGU", "train_set"),
        "bpRNA": ("b", "GGA", "valid_set"),
        "PDB-RNA": ("c", "CC", "test_set"),
    }
    header = "key\tdataset\torig_partition\trfam_acc\trfam_id\trfam_evalue\tclan\tsplit\tcomponent\n"
    membership = header
    for index, (name, (seq_id, sequence, split)) in enumerate(rows.items()):
        (data / f"{name}.csv").write_text(f"id,sequence\n{seq_id},{sequence}\n")
        membership += f"{name}__{seq_id}\t{name}\treleased\t\t\t\t\t{split}\tc{index}\n"
    for level in LEVELS:  # the motif level drops the train row
        (levels / level).mkdir(parents=True)
        text = membership.replace("train_set", "dropped") if level == "motif" else membership
        (levels / level / "membership.tsv").write_text(text)
    sizes = {"train_set": 1, "valid_set": 1, "test_set": 1}
    summary = levels / "summary.json"
    summary.write_text(json.dumps({"sizes": {"clan": sizes, "motif": sizes | {"train_set": 0}}}))
    command = ["table", "--levels-dir", str(levels), "--data-dir", str(data), "--output", str(tmp_path / "splits.csv")]

    cli.main(command)
    table = pd.read_csv(tmp_path / "splits.csv")
    assert table[["key", "length", "clan_split", "motif_split", "clan_component"]].values.tolist() == [
        ["ArchiveII__a", 4, "train", "dropped", "c0"],
        ["bpRNA__b", 3, "valid", "valid", "c1"],
        ["PDB-RNA__c", 2, "test", "test", "c2"],
    ]
    summary.write_text(json.dumps({"sizes": {"clan": sizes | {"test_set": 2}, "motif": sizes | {"train_set": 0}}}))
    with pytest.raises(ValueError, match="partition sizes"):
        cli.main(command)


def test_check_table_refuses_a_family_shared_by_train_and_test() -> None:
    import pandas as pd

    from riboloop_bench.folding.stacked_splits.table import check_table

    table = pd.DataFrame(
        {
            "key": ["D__a", "D__b"],
            "dataset": ["D", "D"],
            "id": ["a", "b"],
            "clan_split": ["train", "test"],
            "motif_split": ["train", "test"],
            "clan_component": ["c0", "c1"],
            "rfam_id": ["tRNA", "tRNA"],
            "clan": ["", ""],
        }
    )
    sizes = {"train_set": 1, "valid_set": 0, "test_set": 1}
    with pytest.raises(ValueError, match="rfam_id"):
        check_table(table, {"sizes": {"clan": sizes, "motif": sizes}})


def test_groups_join_identical_sequences_and_assignment_keeps_components_whole() -> None:
    from riboloop_bench.folding.stacked_splits.components import sequence_groups
    from riboloop_bench.folding.stacked_splits.partition import assign

    groups = sequence_groups({"b": "ACGU", "a": "ACGT", "c": "GGGG"})
    assert groups == {"a": "a", "b": "a", "c": "c"}
    components = {
        "component_1": ["k1", "k2", "k3", "k4", "k5", "k6", "k7"],
        "component_2": ["k8", "k9"],
        "component_3": ["k10"],
    }
    split_of = assign(components, 0.7, 0.1)
    assert {split_of[key] for key in components["component_1"]} == {"train_set"}
    assert split_of["k8"] == "test_set" and split_of["k10"] == "valid_set"


def test_components_link_by_hits_family_and_clan(tmp_path: Path) -> None:
    from riboloop_bench.folding.stacked_splits.components import build_components, read_links

    tbl = tmp_path / "tbl"
    tbl.mkdir()
    row = "{name} {acc} {query} - cm 1 2 1 2 + - 1 0.5 0.0 50 {evalue} ! x\n"
    (tbl / "c.tbl").write_text(
        "# comment\n"
        + row.format(name="famA", acc="RF1", query="s1", evalue="1e-9")
        + row.format(name="famA", acc="RF1", query="s2", evalue="1e-9")
        + row.format(name="famB", acc="RF2", query="s3", evalue="1e-9")
        + row.format(name="famC", acc="RF3", query="s4", evalue="1e-4")
    )
    clanin = tmp_path / "clanin"
    clanin.write_text("CL1\tfamB\tfamC\n")
    (tmp_path / "extra.tsv").write_text("s5\ts6\n")
    groups = dict.fromkeys(["s1", "s2", "s3", "s4", "s5", "s6", "s7"], "")
    groups = {key: key for key in groups}
    found = build_components(
        groups,
        links=[("s2", "s5")] + read_links(tmp_path / "extra.tsv"),
        tbl_dir=tbl,
        clanin=clanin,
        family_evalue=1e-5,
        attach_evalue=1e-3,
    )
    assert list(found.values()) == [["s1", "s2", "s5", "s6"], ["s3", "s4"], ["s7"]]
    assert list(found) == ["component_1", "component_2", "component_3"]


def test_flagged_pairs_use_both_coverages(tmp_path: Path) -> None:
    from riboloop_bench.folding.stacked_splits.leakage import read_hits

    hits = tmp_path / "hits.tsv"
    # query, target, fident, alnlen, qlen, tlen, qcov, tcov, evalue, bits
    hits.write_text(
        "q1\tt1\t0.9\t20\t20\t22\t1.0\t0.9\t1e-5\t30\n"
        "q2\tt1\t0.9\t20\t20\t100\t1.0\t0.2\t1e-5\t30\n"
        "q3\tt1\t0.2\t20\t20\t20\t1.0\t1.0\t1e-5\t30\n"
        "q4\tq4\t1.0\t20\t20\t20\t1.0\t1.0\t1e-5\t30\n"
    )
    assert read_hits(hits, 0.3, 0.8) == [("q1", "t1")]


def test_pooled_embeddings_link_the_per_dataset_files(tmp_path: Path) -> None:
    import h5py
    import numpy as np

    from riboloop_bench.folding.stacked_splits.pooled_embeddings import (
        ensure_pooled_embeddings,
        missing_embedding_ids,
    )

    with pytest.raises(FileNotFoundError, match="M_ArchiveII.h5"):
        ensure_pooled_embeddings(tmp_path, "M")
    for name in ("ArchiveII", "bpRNA", "PDB-RNA"):
        with h5py.File(tmp_path / f"M_{name}.h5", "w") as handle:
            handle.create_dataset("x", data=np.full((2, 3), len(name), dtype=np.float32))
    pooled = ensure_pooled_embeddings(tmp_path, "M")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "M_ArchiveII.h5",
        "M_PDB-RNA.h5",
        "M_Pooled.h5",
        "M_bpRNA.h5",
    ]
    with h5py.File(pooled, "r") as handle:
        assert handle["bpRNA__x"][0, 0] == 5
        assert handle.get("PDB-RNA__x", getlink=True).filename == "M_PDB-RNA.h5"
    assert missing_embedding_ids(pooled, ["ArchiveII__x", "bpRNA__y"]) == ["bpRNA__y"]
