"""Train and test tables of a stacked level, in the format the upstream predictor reads.

Like the released units, a level trains on every non-test row (``train`` and ``valid``) and tests on ``test``;
``dropped`` sequences are unused. Sequences keep the released text and are keyed ``<dataset>__<id>``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from riboloop_bench.folding.stacked_splits.constants import FOLDING_TABLES, LEVELS

TRAIN_PARTITIONS = ("train", "valid")
TEST_PARTITION = "test"
COLUMNS = ["sequence", "base_pairs"]


def read_released_tables(data_dir: Path) -> pd.DataFrame:
    """Return the sequences and base pairs of ArchiveII, bpRNA and PDB-RNA, indexed by ``<dataset>__<id>``."""
    frames = []
    for name in FOLDING_TABLES:
        table = pd.read_csv(
            data_dir / f"{name}.csv", usecols=["id", "sequence", "base_pairs"], dtype=str, keep_default_na=False
        )
        table["id"] = name + "__" + table["id"]
        frames.append(table.set_index("id")[COLUMNS])
    return pd.concat(frames)


def stacked_partition(level: str, splits_path: Path, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the ``(train, test)`` tables of one level, indexed by ``id``, with the released text.

    Raises ``ValueError`` for an unknown level, a split table without the level, keys missing from the released
    tables, or an empty partition.
    """
    if level not in LEVELS:
        raise ValueError(f"Unknown stacked level {level!r}; known: {', '.join(LEVELS)}")
    column = f"{level}_split"
    header = pd.read_csv(splits_path, nrows=0)
    if "key" not in header or column not in header:
        raise ValueError(f"{splits_path} needs the columns key and {column}")
    splits = pd.read_csv(splits_path, usecols=["key", column], dtype=str, keep_default_na=False)
    released = read_released_tables(data_dir)
    unknown = set(splits["key"]) - set(released.index)
    if unknown:
        raise ValueError(f"{len(unknown)} split keys are not in the released tables, e.g. {sorted(unknown)[:3]}")
    train_keys = splits.loc[splits[column].isin(TRAIN_PARTITIONS), "key"].tolist()
    test_keys = splits.loc[splits[column] == TEST_PARTITION, "key"].tolist()
    if not train_keys or not test_keys:
        raise ValueError(f"The {level} level has {len(train_keys)} train and {len(test_keys)} test sequences")
    return released.loc[train_keys], released.loc[test_keys]
