"""Run one paper-compatible training and test unit with the upstream predictor.

A unit trains one predictor and tests it:

- ``archiveii-kfold`` (fold ``0``-``4``) and ``archiveii-famfold`` (fold = held-out family):
  train on every non-test row of the released split, test on ``test``;
- ``bprna``: train on TR0+VL0 (as the released code does), test on TS0 and on bpRNA-new;
- ``pdb-rna``: train on ``train``, test on ``test``;
- ``stacked-<level>`` (optional): train on the ``train`` and ``valid`` sequences of a stacked split level, test on
  its ``test`` sequences (:mod:`riboloop_bench.folding.stacked_splits`).

Training and testing run the patched upstream ``src/train_model.py`` / ``src/test_model.py`` as
subprocesses from the upstream root, so the embeddings must be at
``<upstream>/data/embeddings/<model>_<dataset>.h5``. Completed weights and predictions are reused,
so an interrupted unit resumes. A missing embedding file, or an upstream script that exits without
writing its weights or predictions, raises instead of being reported as complete.
"""

from __future__ import annotations

import filecmp
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from riboloop_bench.folding.config import FAMILIES, STACKED_UNITS, stacked_splits_path
from riboloop_bench.folding.stacked_splits.constants import POOLED_DATASET
from riboloop_bench.folding.stacked_splits.partitions import stacked_partition
from riboloop_bench.folding.upstream import require_upstream


def unit_output_dir(run_dir: Path, model: str, unit: str, fold: str | None) -> Path:
    """Return ``<run_dir>/<model>/<unit>[/fold-<fold>]``."""
    output = run_dir / model / unit
    if fold is not None:
        output /= f"fold-{fold}"
    return output


def embedding_dataset(unit: str) -> str:
    """Return the embedding dataset name used by a unit (``ArchiveII``, ``bpRNA``, ``PDB-RNA`` or ``Pooled``)."""
    if unit in STACKED_UNITS:
        return POOLED_DATASET
    if unit.startswith("archiveii"):
        return "ArchiveII"
    return "bpRNA" if unit == "bprna" else "PDB-RNA"


def prepare_partitions(
    unit: str,
    fold: str | None,
    output: Path,
    *,
    upstream: Path | None = None,
    stacked_splits: Path | None = None,
) -> tuple[Path, list[Path]]:
    """Write the train and test partition CSVs for one unit.

    Args:
        unit: One of :data:`~riboloop_bench.folding.config.UNITS`.
        fold: ArchiveII fold index or family; ``None`` for bpRNA and PDB-RNA.
        output: Unit output directory; CSVs go to ``output/partitions``.
        upstream: Upstream checkout; resolved from the environment when ``None``.
        stacked_splits: Splits table of ``stacked-<level>`` units (default: ``stacked_splits_path()``).

    Returns:
        The train CSV and the test CSVs (``test``, or ``ts0`` and ``new`` for bpRNA).

    Raises:
        ValueError: If an ArchiveII fold is missing or the family is unknown.
        FileNotFoundError: If the stacked splits table of a ``stacked-<level>`` unit does not exist.
    """
    data_dir = require_upstream(upstream) / "data"
    partitions = output / "partitions"
    partitions.mkdir(parents=True, exist_ok=True)

    if unit in STACKED_UNITS:
        splits_path = stacked_splits_path(stacked_splits)
        if not splits_path.is_file():
            raise FileNotFoundError(f"Stacked splits table not found: {splits_path}")
        train, test = stacked_partition(unit.removeprefix("stacked-"), splits_path, data_dir)
        tests = [("test", test)]
    elif unit.startswith("archiveii"):
        data = pd.read_csv(data_dir / "ArchiveII.csv", index_col="id")
        split_name = "ArchiveII_kfold_splits.csv" if unit.endswith("kfold") else "ArchiveII_famfold_splits.csv"
        splits = pd.read_csv(data_dir / split_name, index_col="id")
        if fold is None:
            raise ValueError(f"--fold is required for {unit}")
        fold_value: object = int(fold) if unit.endswith("kfold") else fold
        if unit.endswith("famfold") and fold not in FAMILIES:
            raise ValueError(f"Unknown ArchiveII family: {fold}")
        selected = splits[splits.fold == fold_value]
        train = data.loc[selected[selected.partition != "test"].index]
        tests = [("test", data.loc[selected[selected.partition == "test"].index])]
    elif unit == "bprna":
        data = pd.read_csv(data_dir / "bpRNA.csv", index_col="id")
        splits = pd.read_csv(data_dir / "bpRNA_splits.csv", index_col="id")
        train = data.loc[splits.partition.isin(["TR0", "VL0"])]
        tests = [
            ("ts0", data.loc[splits.partition == "TS0"]),
            ("new", data.loc[splits.partition == "new"]),
        ]
    else:
        data = pd.read_csv(data_dir / "PDB-RNA.csv", index_col="id")
        splits = pd.read_csv(data_dir / "PDB-RNA_splits.csv", index_col="id")
        train = data.loc[splits.partition == "train"]
        tests = [("test", data.loc[splits.partition == "test"])]

    train_path = partitions / "train.csv"
    train.to_csv(train_path)
    test_paths = []
    for name, test in tests:
        path = partitions / f"{name}.csv"
        test.to_csv(path)
        test_paths.append(path)
    return train_path, test_paths


def prepare_stacked_partitions(
    unit: str, output: Path, *, upstream: Path, stacked_splits: Path | None
) -> tuple[Path, list[Path]]:
    """Write the partitions of a stacked unit; refuse to change those an existing run was trained or tested on."""
    fresh = output / ".fresh"
    shutil.rmtree(fresh, ignore_errors=True)
    train, tests = prepare_partitions(unit, None, fresh, upstream=upstream, stacked_splits=stacked_splits)
    current = output / "partitions"
    names = [path.name for path in (train, *tests)]
    same = current.is_dir() and all(
        (current / name).is_file() and filecmp.cmp(fresh / "partitions" / name, current / name, shallow=False)
        for name in names
    )
    if not same and ((output / "weights.pmt").is_file() or any(output.glob("preds_*.csv"))):
        shutil.rmtree(fresh)
        raise RuntimeError(f"The splits table changed since {output} was run; use a new --run-dir")
    if not same:
        shutil.rmtree(current, ignore_errors=True)
        shutil.move(fresh / "partitions", current)
    shutil.rmtree(fresh)
    return current / train.name, [current / path.name for path in tests]


def run(command: list[str], cwd: Path) -> None:
    """Echo and run one command, failing on a non-zero exit."""
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def run_unit(
    embedding_model: str,
    unit: str,
    fold: str | None,
    run_dir: Path,
    *,
    batch_size: int = 4,
    epochs: int = 15,
    learning_rate: float = 1e-4,
    seed: int = 42,
    require_gpu: bool = True,
    upstream: Path | None = None,
    stacked_splits: Path | None = None,
    python: str = sys.executable,
) -> Path:
    """Train (unless ``weights.pmt`` exists) and test (unless predictions exist) one unit.

    Args:
        embedding_model: Embedding name prefix, e.g. ``Riboloop-100M-Base-K12``.
        unit: One of :data:`~riboloop_bench.folding.config.UNITS`.
        fold: ArchiveII fold index or family; ``None`` for bpRNA and PDB-RNA.
        run_dir: Campaign folder.
        batch_size: Predictor batch size.
        epochs: Training epochs.
        learning_rate: Initial Adam learning rate.
        seed: Python/NumPy/PyTorch seed passed to the patched upstream scripts.
        require_gpu: Pass ``--require_gpu`` so upstream refuses to run without a GPU; ``False`` lets it use CPU.
        upstream: Upstream checkout; resolved from the environment when ``None``.
        stacked_splits: Splits table of ``stacked-<level>`` units (default: ``stacked_splits_path()``).
        python: Interpreter for the upstream scripts.

    Returns:
        The unit output directory.
    """
    root = require_upstream(upstream)
    output = unit_output_dir(run_dir.resolve(), embedding_model, unit, fold)
    output.mkdir(parents=True, exist_ok=True)
    if unit in STACKED_UNITS:
        train_path, test_paths = prepare_stacked_partitions(unit, output, upstream=root, stacked_splits=stacked_splits)
    else:
        train_path, test_paths = prepare_partitions(unit, fold, output, upstream=root)
    weights = output / "weights.pmt"
    embedding_name = f"{embedding_model}_{embedding_dataset(unit)}"
    embedding_file = root / "data" / "embeddings" / f"{embedding_name}.h5"

    common = ["--seed", str(seed)]
    if require_gpu:
        common.append("--require_gpu")

    pending_tests = [path for path in test_paths if not (output / f"preds_{path.stem}.csv").is_file()]
    if unit in STACKED_UNITS and (pending_tests or not weights.is_file()):
        # Upstream gives an all-zero embedding to every ID it cannot find, so every ID must resolve.
        from riboloop_bench.folding.stacked_splits.pooled_embeddings import (
            ensure_pooled_embeddings,
            missing_embedding_ids,
        )

        ensure_pooled_embeddings(embedding_file.parent, embedding_model)
        ids = [
            name
            for path in (train_path, *test_paths)
            for name in pd.read_csv(path, usecols=["id"], dtype=str, keep_default_na=False)["id"]
        ]
        missing = missing_embedding_ids(embedding_file, ids)
        if missing:
            raise FileNotFoundError(f"{len(missing)} embeddings missing from {embedding_file}, e.g. {missing[:3]}")
    # Upstream calls exit() (status 0) when the embedding file is missing, so check first.
    if (pending_tests or not weights.is_file()) and not embedding_file.is_file():
        raise FileNotFoundError(f"Embeddings not found: {embedding_file}")

    if not weights.is_file():
        run(
            [
                python,
                "src/train_model.py",
                "--emb",
                embedding_name,
                "--train_partition_path",
                str(train_path),
                "--batch_size",
                str(batch_size),
                "--max_epochs",
                str(epochs),
                "--lr",
                str(learning_rate),
                "--out_path",
                str(output),
                *common,
            ],
            root,
        )
        if not weights.is_file():
            raise RuntimeError(f"Training finished without writing {weights}")

    for test_path in pending_tests:
        prediction = output / f"preds_{test_path.stem}.csv"
        run(
            [
                python,
                "src/test_model.py",
                "--emb",
                embedding_name,
                "--test_partition_path",
                str(test_path),
                "--batch_size",
                str(batch_size),
                "--out_path",
                str(output),
                "--weights_path",
                str(weights),
                *common,
            ],
            root,
        )
        if not prediction.is_file():
            raise RuntimeError(f"Testing finished without writing {prediction}")

    print(f"completed model={embedding_model} unit={unit} fold={fold}")
    return output
