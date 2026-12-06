import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from riboloop_bench.phylobench import metrics
from riboloop_bench.phylobench.embed import windows
from riboloop_bench.phylobench.mito import trna_family
from riboloop_bench.phylobench.taxonomy import internal_nodes


def species_table() -> pd.DataFrame:
    """Two classes x two orders x two families x two genera x two species: a fully nested taxonomy."""
    rows = []
    for c, o, f, g, s in np.ndindex(2, 2, 2, 2, 2):
        rank = dict(**{"class": f"c{c}"}, order=f"{c}{o}", family=f"{c}{o}{f}", genus=f"{c}{o}{f}{g}")
        lineage = [10 + c, 100 + 10 * c + o, 1000 + 100 * c + 10 * o + f, 20000 + 1000 * c + 100 * o + 10 * f + g]
        lineage.append(lineage[-1] * 10 + s)
        rows.append(dict(ncbi_lineage=";".join(map(str, [1, 2, *lineage])), **rank))
    return pd.DataFrame(rows)


def patristic(table: pd.DataFrame) -> np.ndarray:
    lineages = [tuple(int(t) for t in p.split(";")) for p in table.ncbi_lineage]
    depth = len(lineages[0])
    n = len(lineages)
    return np.array(
        [[2 * (depth - metrics.common_prefix(lineages[i], lineages[j])) for j in range(n)] for i in range(n)],
        dtype=float,
    )


def test_quartet_topology_handles_resolution_and_polytomy():
    assert metrics.quartet_topology([(1, 2, 3), (1, 2, 4), (1, 5, 6), (1, 5, 7)]) == 0
    assert metrics.quartet_topology([(1, 2, 3), (1, 5, 6), (1, 2, 4), (1, 5, 7)]) == 1
    assert metrics.quartet_topology([(1, 2), (1, 3), (1, 4), (1, 5)]) == -1  # star
    assert metrics.quartet_topology([(1, 2, 3), (1, 2, 4), (1, 5), (1, 6)]) == 0  # ((a,b),c,d)


def test_sampled_quartets_are_stratified_and_perfect_distances_score_one():
    table = species_table()
    quartets = metrics.sample_quartets(table, 20, seed=1)
    assert set(quartets.stratum) == {"family", "order", "class", "above class"}
    distance = patristic(table)
    topology = quartets.topology.to_numpy()
    correct = metrics.four_point(metrics.quartet_pair_distances(lambda a, b: distance[a, b], quartets), topology)
    assert correct.mean() == pytest.approx(1.0)
    flat = metrics.four_point(metrics.quartet_pair_distances(lambda a, b: np.ones(len(a)), quartets), topology)
    assert flat.mean() == pytest.approx(1 / 3)


def test_neighbor_joining_recovers_every_taxonomy_clade_from_additive_distances():
    table = species_table()
    assert metrics.clade_recovery(patristic(table), table) == pytest.approx(1.0)


def test_clock_correlation_is_one_for_monotone_distances():
    ages = np.array([0.0, 1.0, 5.0, 9.0, 20.0])
    times = np.abs(ages[:, None] - ages[None])
    rho, values = metrics.clock_correlation(np.sqrt(times), times)
    assert rho == pytest.approx(1.0) and len(values) == 5


def test_transforms_and_kmers():
    x = np.random.default_rng(0).normal(size=(50, 8))
    assert np.allclose(metrics.transform(x, "zscore").std(axis=0), 1)
    white = metrics.transform(x, "whiten", components=4)
    assert white.shape == (50, 4) and np.allclose(white.T @ white / 50, np.eye(4), atol=1e-8)
    counts = metrics.kmer_features(["ACGUA", "AAAA"], 2)
    assert counts.shape == (2, 16) and np.allclose(counts.sum(axis=1), 1)
    assert counts[1, 0] == pytest.approx(1.0)


def test_windows_cover_the_sequence_without_exceeding_the_limit():
    sequence = "A" * 1001
    parts = windows(sequence, 510)
    assert "".join(parts) == sequence and max(map(len, parts)) <= 510 and len(parts) == 2
    assert windows("ACGU", 10) == ["ACGU"]


def test_trna_family_splits_leucine_by_anticodon_and_drops_unknown_copies():
    assert trna_family({"product": ["tRNA-Phe"]}) == "tRNA-Phe"
    assert trna_family({"product": ["tRNA-Leu"], "anticodon": ["(pos:3230..3232,aa:Leu,seq:taa)"]}) == "tRNA-Leu-UUR"
    assert trna_family({"product": ["tRNA-Ser"]}) is None


def test_internal_nodes_pick_one_spanning_pair_per_split():
    pairs = internal_nodes({"a": [1, 2, 3], "b": [1, 2, 4], "c": [1, 5]})
    assert set(pairs) == {1, 2} and set(pairs[2]) == {"a", "b"}


def test_segmented_kmers_concatenate_one_profile_per_position_bin():
    from riboloop_bench.phylobench.evaluate import kmer_representation

    sequences = pd.DataFrame(dict(species_id=["s1"], family=["g"], sequence=["AAAAUUUU"]))
    features = kmer_representation(sequences, ["s1"], ["g"], 1, segments=2)["g"]
    assert features.shape == (1, 8)
    assert np.allclose(features[0], [1, 0, 0, 0, 0, 0, 0, 1])


def test_choose_panel_takes_one_species_per_family_with_group_quotas():
    from riboloop_bench.phylobench.vertmito import choose_panel

    species = pd.DataFrame(
        dict(family=[f"f{i // 2}" for i in range(40)], group=["A"] * 30 + ["B"] * 10),
        index=[f"s{i}" for i in range(40)],
    )
    picked = choose_panel(species, 10, np.random.default_rng(0))
    chosen = species.loc[picked]
    assert chosen.family.is_unique and set(chosen.group) == {"A", "B"}
    assert list(picked) == list(choose_panel(species, 10, np.random.default_rng(0)))  # seeded, reproducible


def test_segment_count_reads_the_header_and_unit_mean_scales_off_diagonal(tmp_path):
    from riboloop_bench.phylobench.evaluate import segment_count, unit_mean

    np.savez_compressed(tmp_path / "seg.npz", pooled=np.zeros((3, 4)), segments=np.zeros((3, 8, 4), np.float16))
    np.savez_compressed(tmp_path / "mean.npz", pooled=np.zeros((3, 4)))
    assert segment_count(tmp_path / "seg.npz") == 8
    assert segment_count(tmp_path / "mean.npz") == 0
    scaled = unit_mean(np.array([[0.0, 2.0], [2.0, 0.0]]))
    assert scaled[0, 1] == 1.0 and scaled[0, 0] == 0.0
    assert (unit_mean(np.zeros((2, 2))) == 0).all()


def test_help_loads_neither_pandas_nor_the_scoring_pipeline():
    probe = (
        "import sys\nfrom riboloop_bench.phylobench import cli\n"
        "try:\n    cli.main(['evaluate', '--help'])\nexcept SystemExit as stop:\n    assert stop.code == 0\n"
        "assert not {'pandas', 'scipy'} & set(sys.modules), 'heavy import at help time'\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr


def test_export_collects_the_figure_tables_of_evaluate_and_clock(tmp_path):
    from riboloop_bench.phylobench import cli
    from riboloop_bench.phylobench.evaluate import ALL

    data, evaluation, clock, out = (tmp_path / name for name in ("data", "eval", "clock", "out"))
    for folder in (data, evaluation, clock):
        folder.mkdir()
    columns = dict(organism=["a", "b"], group="g", class_name="c", order_name="o", family_name="f")
    pd.DataFrame(dict(species_id=["s1", "s2"], clock=[True, False], **columns)).to_csv(
        data / "species.tsv", sep="\t", index=False
    )
    pd.DataFrame(dict(stratum=["family", "order"], a=[0, 1])).to_csv(data / "quartets_test.tsv", sep="\t", index=False)
    for name in ("test_scores", "panel_metrics"):
        pd.DataFrame(dict(representation=["M"], value=[0.5])).to_csv(evaluation / f"{name}.tsv", sep="\t", index=False)
    grid = pd.DataFrame(dict(family=[ALL, "12S-rRNA"], accuracy=[0.6, 0.7]))
    grid.to_csv(evaluation / "dev_grid.tsv", sep="\t", index=False)
    (evaluation / "selection.json").write_text('{"M": {"mode": "raw"}}')
    np.save(evaluation / "panel_times.npy", np.eye(2))
    distance = np.ones((2, 2), np.float32)
    np.savez_compressed(evaluation / "panel_M.npz", ids=["s1"], **{ALL: distance, f"quartets|{ALL}": [True, False]})
    pd.DataFrame(dict(representation=["M"], clock_rho=[0.3])).to_csv(clock / "clock_test.tsv", sep="\t", index=False)
    np.savez_compressed(clock / "clock_M.npz", ids=["s1"], distance=distance, **{f"clock|{ALL}": [0.1, 0.2]})
    cli.main(["export", "--evaluations", str(evaluation), "--clock", str(clock), "--trees", "M"]
             + ["--data-dir", str(data), "--output-dir", str(out)])  # fmt: skip
    assert pd.read_csv(out / "dev_grid.tsv", sep="\t").family.tolist() == [ALL]
    assert pd.read_csv(out / "quartets_correct.tsv.gz", sep="\t").M.tolist() == [True, False]
    assert pd.read_csv(out / "clock_anchors.tsv", sep="\t").M.tolist() == [0.1, 0.2]
    assert pd.read_csv(out / "panel_species.tsv", sep="\t").species_id.tolist() == ["s1"]
    assert pd.read_csv(out / "quartets_test_strata.tsv", sep="\t").columns.tolist() == ["stratum"]
    with np.load(out / "panel_M.npz") as panel, np.load(out / "clock_M.npz") as timing:
        assert sorted(panel) == sorted(timing) == ["distance", "ids"]
    assert (out / "selection.json").exists() and (out / "panel_times.npy").exists()
