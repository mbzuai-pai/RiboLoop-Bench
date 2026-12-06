"""PhyloBench runs: readout selection on dev and scoring on test (`evaluate`), the clock readout (`clock`) and the
figure tables (`export`). Command-line options are parsed in :mod:`riboloop_bench.phylobench.cli`."""

from __future__ import annotations

import argparse
import json
import shutil
from typing import Any, cast

import numpy as np
import pandas as pd

from riboloop_bench.phylobench.evaluate import ALL
from riboloop_bench.phylobench.metrics import clock_correlation


def load_inputs(args: argparse.Namespace) -> dict[str, Any]:
    from riboloop_bench.phylobench import evaluate as ev

    species = pd.read_csv(args.data_dir / "species.tsv", sep="\t", index_col="species_id")
    sequences = pd.read_csv(args.data_dir / "sequences.tsv.gz", sep="\t", keep_default_na=False)
    families = sorted(sequences.family.unique(), key=lambda f: (not f.startswith("12S"), f))
    panel = species[species.clock]
    quartets = {s: pd.read_csv(args.quartets / f"quartets_{s}.tsv", sep="\t") for s in ("dev", "test")}
    for split, table in quartets.items():
        ids = species[species.split == split].index.to_numpy()
        if not (ids[table.a.to_numpy()] == table.a_id.to_numpy()).all():
            raise ValueError(f"{split} quartets do not match the species table")
    return dict(
        species=species,
        sequences=sequences,
        families=families,
        panel=panel,
        quartets=quartets,
        times=ev.clock_times(args.data_dir, panel),
    )


def evaluate_one(name: str, args: argparse.Namespace) -> dict[str, Any]:
    """Dev grid search, test scores with the selected and the default readout, and clock-panel metrics."""
    from riboloop_bench.phylobench import evaluate as ev

    inputs = load_inputs(args)
    species, sequences, families, panel = inputs["species"], inputs["sequences"], inputs["families"], inputs["panel"]
    # Readouts: pooling (whole-sequence mean, or S relative-position segments) x transform x distance (x k).
    loaders = representation_loaders(name, args, sequences, families)
    ids = {s: species[species.split == s].index.tolist() for s in ("dev", "test")}
    dev_rows, best = [], None
    for (pool, k), load in loaders.items():
        features = load(ids["dev"])
        for mode, metric in ev.CONFIGS:
            table = ev.score(features, inputs["quartets"]["dev"], mode, metric)
            dev_rows.append(table.assign(representation=name, pool=pool, k=k, mode=mode, metric=metric))
            value = table.query("family == @ev.ALL and stratum == 'macro'").accuracy.item()
            if best is None or value > best[0]:
                best = (value, pool, k, mode, metric)
    assert best is not None
    _, pool, k, mode, metric = best
    load = loaders[(pool, k)]
    default = loaders[("mean", k if name == "k-mer" else None)]
    test_rows = []
    correct: dict[str, np.ndarray] = {}
    for label, loader, (m, d) in (("selected", load, (mode, metric)), ("default", default, ("raw", "cosine"))):
        table = ev.score(
            loader(ids["test"]), inputs["quartets"]["test"], m, d, keep=correct if label == "selected" else None
        )
        pooled = pool if label == "selected" else "mean"
        test_rows.append(table.assign(representation=name, readout=label, pool=pooled, k=k, mode=m, metric=d))
    distance = ev.matrices(load(panel.index.tolist()), mode, metric)
    panel_table, anchors = ev.panel_metrics(distance, panel, inputs["times"], [families[0], ev.ALL])
    panel_table = panel_table.assign(representation=name)
    cast(Any, np.savez_compressed)(
        args.output_dir / f"panel_{name}.npz",
        ids=panel.index.to_numpy(dtype=str),
        **{g: distance[g].astype(np.float32) for g in (families[0], ev.ALL)},
        **anchors,
        **{f"quartets|{g}": correct[g] for g in (families[0], ev.ALL)},
    )
    print(f"{name}: selected {pool} k={k} {mode}/{metric}, dev macro {best[0]:.4f}", flush=True)
    return dict(
        dev=pd.concat(dev_rows),
        test=pd.concat(test_rows),
        panel=panel_table,
        selection=dict(pool=pool, k=k, mode=mode, metric=metric, dev_macro=best[0]),
    )


def representation_loaders(
    name: str, args: argparse.Namespace, sequences: pd.DataFrame, families: list[str]
) -> dict[tuple[str, int | None], Any]:
    """(pooling, k) -> loader(species ids) -> features, for one model or the k-mer baseline.

    Models and k-mers get the same pooling options: a model file without `--segments` S means would silently
    lose the segment readout that k-mers get, so that is an error (pass `--segments 0` to compare means only).
    """
    from riboloop_bench.phylobench import evaluate as ev

    if name == "k-mer":
        return {
            (pool, k): (lambda ids, k=k, s=s: ev.kmer_representation(sequences, ids, families, k, segments=s))
            for k in ev.KMERS
            for pool, s in (("mean", 0), ("segments", args.segments))
            if (pool == "mean" or s) and not (s and k > ev.MAX_SEGMENT_K)
        }
    path = args.run_dir / "embeddings" / f"{name}.npz"
    loaders: dict[tuple[str, int | None], Any] = {("mean", None): lambda ids: ev.model_features(path, ids, families)}
    if args.segments:
        stored = ev.segment_count(path)
        if stored != args.segments:
            raise ValueError(
                f"{path} stores {stored} segments, not {args.segments}; re-extract with --segments {args.segments}"
            )
        loaders[("segments", None)] = lambda ids: ev.model_features(path, ids, families, key="segments")
    return loaders


def clock_one(name: str, args: argparse.Namespace) -> dict[str, Any]:
    """Clock readout chosen on the dev clock panel (all genes), then scored once on the test clock panel."""
    from riboloop_bench.phylobench import evaluate as ev

    inputs = load_inputs(args)
    species, sequences, families = inputs["species"], inputs["sequences"], inputs["families"]
    dev_panel = species[species.clock_dev]
    dev_times = ev.clock_times(args.data_dir, dev_panel, "clock_node_ages_dev.tsv")
    loaders = representation_loaders(name, args, sequences, families)
    rows, best = [], None
    for (pool, k), load in loaders.items():
        features = load(dev_panel.index.tolist())
        for mode, metric in ev.CONFIGS:
            rho, _ = clock_correlation(ev.matrices(features, mode, metric)[ev.ALL], dev_times)
            rows.append(dict(representation=name, pool=pool, k=k, mode=mode, metric=metric, dev_clock_rho=rho))
            if best is None or rho > best[0]:
                best = (rho, pool, k, mode, metric)
    assert best is not None
    _, pool, k, mode, metric = best
    panel = inputs["panel"]
    distance = ev.matrices(loaders[(pool, k)](panel.index.tolist()), mode, metric)
    out = {}
    tests = []
    for gene in (families[0], ev.ALL):
        rho, anchors = clock_correlation(distance[gene], inputs["times"])
        out[f"clock|{gene}"] = anchors
        tests.append(dict(representation=name, family=gene, clock_rho=rho, pool=pool, k=k, mode=mode, metric=metric))
    cast(Any, np.savez_compressed)(
        args.output_dir / f"clock_{name}.npz",
        ids=panel.index.to_numpy(dtype=str),
        distance=distance[ev.ALL].astype(np.float32),
        **out,
    )
    print(
        f"{name}: clock readout {pool} k={k} {mode}/{metric}, dev {best[0]:.4f}, test {tests[-1]['clock_rho']:.4f}",
        flush=True,
    )
    return dict(dev=pd.DataFrame(rows), test=pd.DataFrame(tests))


def clock(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = [*args.models, "k-mer"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(clock_one, names, [args] * len(names)))
    pd.concat(r["dev"] for r in results).to_csv(args.output_dir / "clock_dev_grid.tsv", sep="\t", index=False)
    pd.concat(r["test"] for r in results).to_csv(args.output_dir / "clock_test.tsv", sep="\t", index=False)


def evaluate(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = [*args.models] + ([] if args.skip_kmer else ["k-mer"])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip(names, pool.map(evaluate_one, names, [args] * len(names)), strict=True))
    for key, filename in (("dev", "dev_grid"), ("test", "test_scores"), ("panel", "panel_metrics")):
        pd.concat(r[key] for r in results.values()).to_csv(args.output_dir / f"{filename}.tsv", sep="\t", index=False)
    selection = {name: r["selection"] for name, r in results.items()}
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2, default=str))
    np.save(args.output_dir / "panel_times.npy", load_inputs(args)["times"])


def export(args: argparse.Namespace) -> None:
    """Collect the small tables that summary figures need from `evaluate` and `clock` outputs.

    Writes to `--output-dir`: `test_scores.tsv`, `panel_metrics.tsv`, `dev_grid.tsv` (all-gene rows),
    `selection.json`, `quartets_correct.tsv.gz` (per-quartet test correctness of every representation, all genes),
    `clock_test.tsv`, `clock_anchors.tsv` (per-anchor test clock rho), `panel_species.tsv`, `panel_times.npy`,
    `quartets_test_strata.tsv`, and for each `--trees` model `panel_<model>.npz` (topology readout) and
    `clock_<model>.npz` (clock readout), each holding the all-gene clock-panel distance matrix.
    """
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[pd.DataFrame]] = {"test_scores": [], "panel_metrics": [], "dev_grid": []}
    selection: dict[str, object] = {}
    anchors, quartets = {}, {}
    for folder in args.evaluations:
        for name in tables:
            tables[name].append(pd.read_csv(folder / f"{name}.tsv", sep="\t"))
        selection.update(json.loads((folder / "selection.json").read_text()))
        for path in sorted(folder.glob("panel_*.npz")):
            model = path.stem.removeprefix("panel_")
            with np.load(path) as saved:
                quartets[model] = saved[f"quartets|{ALL}"]
                if model in args.trees:
                    np.savez_compressed(out / f"panel_{model}.npz", ids=saved["ids"], distance=saved[ALL])
        shutil.copy(folder / "panel_times.npy", out / "panel_times.npy")
    # Clock scores come from readouts chosen on the dev clock panel, not from the topology readout.
    shutil.copy(args.clock / "clock_test.tsv", out / "clock_test.tsv")
    for path in sorted(args.clock.glob("clock_*.npz")):
        model = path.stem.removeprefix("clock_")
        with np.load(path) as saved:
            anchors[model] = saved[f"clock|{ALL}"]
            if model in args.trees:
                np.savez_compressed(out / f"clock_{model}.npz", ids=saved["ids"], distance=saved["distance"])
    missing = sorted(set(args.trees) - {p.stem.removeprefix("clock_") for p in args.clock.glob("clock_*.npz")})
    if missing:
        raise ValueError(f"--trees models without clock outputs: {missing}")
    for name, parts in tables.items():
        table = pd.concat(parts)
        if name == "dev_grid":
            table = table[table.family == ALL]
        table.to_csv(out / f"{name}.tsv", sep="\t", index=False)
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    pd.DataFrame(anchors).to_csv(out / "clock_anchors.tsv", sep="\t", index=False)
    pd.DataFrame(quartets).to_csv(out / "quartets_correct.tsv.gz", sep="\t", index=False)
    species = pd.read_csv(args.data_dir / "species.tsv", sep="\t", index_col="species_id")
    columns = ["organism", "group", "class_name", "order_name", "family_name"]
    species[species.clock][columns].to_csv(out / "panel_species.tsv", sep="\t")
    quartet_strata = pd.read_csv(args.data_dir / "quartets_test.tsv", sep="\t")[["stratum"]]
    quartet_strata.to_csv(out / "quartets_test_strata.tsv", sep="\t", index=False)
