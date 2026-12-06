"""Match loops to RNA 3D Motif Atlas groups and hold groups out of train and valid for the ``motif`` level.

Structures go through ``bpRNA.pl``; hairpins and internal loops are matched to Atlas instances by exact sequence.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from riboloop_bench.folding.stacked_splits.pooling import PoolRecord

#: Common modified nucleotides in Motif Atlas unit ids, mapped to their parent base.
MODIFIED = {
    "PSU": "U", "5MU": "U", "H2U": "U", "4SU": "U", "OMU": "U", "UR3": "U", "5BU": "U",
    "1MA": "A", "MA6": "A", "6MZ": "A", "2MA": "A", "A2M": "A", "T6A": "A", "MIA": "A",
    "2MG": "G", "M2G": "G", "7MG": "G", "OMG": "G", "1MG": "G", "YYG": "G", "QUO": "G",
    "5MC": "C", "OMC": "C", "4AC": "C", "M5M": "C", "CBV": "C",
}  # fmt: skip

#: Coarse motif classes from Motif Atlas annotations (first match wins).
CLASSES = [
    ("kink-turn", r"kink[- ]turn|k-turn"),
    ("sarcin-ricin", r"sarcin|s-turn|bulged-g"),
    ("c-loop", r"c-loop"),
    ("t-loop", r"t-loop"),
    ("gnra", r"gnra"),
    ("uncg", r"uncg"),
    ("anticodon-loop", r"anticodon"),
    ("d-loop", r"d-loop"),
    ("loop-e", r"loop e"),
    ("tandem-ga", r"tandem.*(ga|ag)|sheared"),
    ("platform", r"platform"),
    ("single-bulge", r"single bulged"),
    ("noncanonical-cww", r"non-canonical cww"),
]

PAIR = r"\((\d+),(\d+)\)"
ELEMENT_COLUMNS = ["key", "element", "type", "seq_key", "motif_ids", "motif_class", "motif_annotation"]
STRUCTURE_COLUMNS = [
    "key", "dataset", "length", "n_stem", "n_hairpin", "n_bulge", "n_internal", "n_multiloop", "max_junction_way",
    "n_pk", "n_ncbp", "n_loops", "n_loops_matched", "motif_classes", "motif_ids",
]  # fmt: skip

Index = dict[str, Counter[str]]
Meta = dict[str, tuple[str, str]]


def write_bpseq(records: list[PoolRecord], out_dir: Path) -> dict[str, tuple[int, int]]:
    """Write one ``.bpseq`` file per structure; return ``{dataset: (structures, pairs dropped)}``.

    A pair is dropped if it is a self pair, lies outside the sequence, or reuses a base that already has a partner.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, tuple[int, int]] = {}
    for record in records:
        length = len(record.sequence)
        partner = [0] * (length + 1)
        dropped = 0
        for i, j in sorted(tuple(sorted(pair)) for pair in record.base_pairs):
            if i == j or not (1 <= i <= length and 1 <= j <= length) or partner[i] or partner[j]:
                dropped += 1
                continue
            partner[i], partner[j] = j, i
        with open(out_dir / f"{record.key}.bpseq", "w") as handle:
            for position in range(1, length + 1):
                handle.write(f"{position} {record.sequence[position - 1]} {partner[position]}\n")
        count, total = stats.get(record.dataset, (0, 0))
        stats[record.dataset] = (count + 1, total + dropped)
    return stats


def _base(unit: str) -> str | None:
    base = unit.split("|")[3]
    return base if base in "ACGU" else MODIFIED.get(base)


def load_atlas(atlas_dir: Path, kind: str) -> tuple[Index, Meta]:
    """Read ``<kind>_current.json`` (``HL`` or ``IL``).

    Returns ``{sequence key: Counter of motif ids}`` and ``{motif id: (annotation, class)}``.
    """
    index: Index = defaultdict(Counter)
    meta: Meta = {}
    for motif in json.loads((atlas_dir / f"{kind}_current.json").read_text()):
        names = sorted(
            {value.replace(" (H)", "").strip() for value in (motif.get("annotations") or {}).values() if value}
        )
        label = "; ".join(names)
        motif_class = next((name for name, pattern in CLASSES if re.search(pattern, label, re.I)), "")
        meta[motif["motif_id"]] = (label, motif_class)
        breaks = [int(value) for value in (motif.get("chainbreak") or [])]
        for instance in motif["alignment"].values():
            bases = [_base(instance[str(i)]) for i in range(1, len(instance) + 1)]
            if None in bases:
                continue
            sequence = "".join(base for base in bases if base)
            if kind == "HL":
                index[sequence][motif["motif_id"]] += 1
            elif len(breaks) == 1:
                first, second = sequence[: breaks[0]], sequence[breaks[0] :]
                index[f"{first}*{second}"][motif["motif_id"]] += 1
                index[f"{second}*{first}"][motif["motif_id"]] += 1
    return index, meta


@dataclass
class Elements:
    """Structural elements of one ``.st`` file."""

    hairpins: list[tuple[str, int, int]]
    bulges: list[tuple[str, int, int, int, int]]
    internal: dict[str, dict[str, tuple[int, int]]]
    multiloops: dict[str, dict[str, int]]
    stems: int = 0
    pseudoknots: int = 0
    noncanonical: int = 0


def parse_st(path: Path) -> tuple[str, str, Elements]:
    """Parse a ``bpRNA`` structure-type file into its sequence, dot-bracket and elements."""
    lines = path.read_text().splitlines()
    head = [line for line in lines if not line.startswith("#")]
    sequence, dotbracket = head[0], head[1]
    elements = Elements([], [], defaultdict(dict), defaultdict(dict))
    for line in head[4:]:
        tag = line.split()[0]
        if re.fullmatch(r"S\d+", tag):
            elements.stems += 1
        elif re.fullmatch(r"H\d+", tag):
            match = re.match(rf'H\d+ (\d+)\.\.(\d+) "(\w*)" {PAIR}', line)
            assert match
            elements.hairpins.append((tag, int(match.group(4)), int(match.group(5))))
        elif re.fullmatch(r"B\d+", tag):
            match = re.match(rf'B\d+ (\d+)\.\.(\d+) "(\w*)" {PAIR} [^ ]+ {PAIR}', line)
            assert match
            first, second, third, fourth = map(int, match.groups()[3:])
            elements.bulges.append((tag, first, second, third, fourth))
        elif re.fullmatch(r"I\d+\.\d", tag):
            number, side = tag[1:].split(".")
            match = re.match(rf'I[\d.]+ (\d+)\.\.(\d+) "(\w*)" {PAIR}', line)
            assert match
            # strand from the outer pair nucleotide to the inner pair nucleotide
            elements.internal[number][side] = (int(match.group(4)), int(match.group(2)) + 1)
        elif re.fullmatch(r"M\d+\.\d+", tag):
            number, branch = tag[1:].split(".")
            elements.multiloops[number][branch] = 1
        elif re.fullmatch(r"PK\d+", tag):
            elements.pseudoknots += 1
        elif tag.startswith("NCBP"):
            elements.noncanonical += 1
    return sequence, dotbracket, elements


def _lookup(index: Index, meta: Meta, key: str) -> tuple[str, str, str]:
    hits = index.get(key)
    if not hits:
        return "", "", ""
    ids = [motif for motif, _ in hits.most_common()]
    return ",".join(ids), meta[ids[0]][1], meta[ids[0]][0]


def annotate_structures(
    st_dir: Path, atlas_dir: Path, keys: list[str], datasets: dict[str, str], elements_path: Path, structures_path: Path
) -> None:
    """Match the loops of every structure to Motif Atlas groups.

    Writes one row per loop element to ``elements_path`` and one row per structure to ``structures_path``.
    """
    hairpin_index, hairpin_meta = load_atlas(atlas_dir, "HL")
    internal_index, internal_meta = load_atlas(atlas_dir, "IL")
    with (
        open(elements_path, "w", newline="") as elements_file,
        open(structures_path, "w", newline="") as structures_file,
    ):
        elements_writer = csv.writer(elements_file, delimiter="\t")
        elements_writer.writerow(ELEMENT_COLUMNS)
        structures_writer = csv.writer(structures_file, delimiter="\t")
        structures_writer.writerow(STRUCTURE_COLUMNS)
        for key in keys:
            sequence, _, found = parse_st(st_dir / f"{key}.st")
            loops: list[tuple[str, str, str, str, str, str]] = []
            for tag, i, j in found.hairpins:
                loops.append(
                    (tag, "H", sequence[i - 1 : j], *_lookup(hairpin_index, hairpin_meta, sequence[i - 1 : j]))
                )
            for tag, i, j, k, ell in found.bulges:  # a bulge is a two-strand internal loop
                outer, inner = sorted([tuple(sorted((i, j))), tuple(sorted((k, ell)))])
                loop_key = f"{sequence[outer[0] - 1 : inner[0]]}*{sequence[inner[1] - 1 : outer[1]]}"
                loops.append((tag, "B", loop_key, *_lookup(internal_index, internal_meta, loop_key)))
            for number, sides in found.internal.items():
                if set(sides) == {"1", "2"}:
                    (a0, a1), (b0, b1) = sides["1"], sides["2"]
                    loop_key = f"{sequence[a0 - 1 : a1]}*{sequence[b0 - 1 : b1]}"
                    loops.append((f"I{number}", "I", loop_key, *_lookup(internal_index, internal_meta, loop_key)))
            classes: set[str] = set()
            motif_ids: set[str] = set()
            for tag, kind, loop_key, ids, motif_class, annotation in loops:
                elements_writer.writerow([key, tag, kind, loop_key, ids, motif_class, annotation])
                if ids:
                    motif_ids.update(ids.split(","))
                if motif_class:
                    classes.add(motif_class)
            ways = [len(branches) for branches in found.multiloops.values()]
            structures_writer.writerow(
                [
                    key, datasets[key], len(sequence), found.stems, len(found.hairpins), len(found.bulges),
                    len(found.internal), len(ways), max(ways, default=0), found.pseudoknots, found.noncanonical,
                    len(loops), sum(1 for loop in loops if loop[3]), ",".join(sorted(classes)),
                    ",".join(sorted(motif_ids)),
                ]
            )  # fmt: skip


def read_structure_motifs(structures_path: Path) -> dict[str, set[str]]:
    """Return the Motif Atlas groups of every structure from ``structures.tsv``."""
    with open(structures_path, newline="") as handle:
        return {
            row["key"]: {group for group in row["motif_ids"].split(",") if group}
            for row in csv.DictReader(handle, delimiter="\t")
        }


@dataclass
class Holdout:
    """Motif groups held out of train and their effect."""

    groups: list[str]
    dropped: set[str]
    covered: set[str]
    train: int
    test: int


def choose_holdout(split_of: dict[str, str], motif_of: dict[str, set[str]], budget: float) -> Holdout:
    """Choose motif groups to hold out of train and valid, dropping at most ``budget`` of those structures.

    The predictor trains on train and valid, so structures of both with a held-out group are dropped, and test
    structures with that group carry a motif training has never seen. A structure has every group its loops match.
    Groups are picked greedily by new test structures covered per structure dropped; ties go to the smaller name.
    """
    train = {key for key, split in split_of.items() if split in ("train_set", "valid_set")}
    test = {key for key, split in split_of.items() if split == "test_set"}
    in_train: dict[str, set[str]] = defaultdict(set)
    in_test: dict[str, set[str]] = defaultdict(set)
    for key in sorted(train):
        for group in motif_of.get(key, ()):
            in_train[group].add(key)
    for key in sorted(test):
        for group in motif_of.get(key, ()):
            in_test[group].add(key)
    already = {group for group in in_test if not in_train.get(group)}
    novel = {key for key in test if motif_of.get(key, set()) & already}
    cap = int(budget * len(train))
    held: list[str] = []
    dropped: set[str] = set()
    covered = set(novel)
    candidates = sorted(group for group in in_test if len(in_test[group]) >= 2 and group not in already)
    while True:
        best, best_score = None, 0.0
        for group in candidates:
            gain = len(in_test[group] - covered)
            cost = len(in_train.get(group, set()) - dropped)
            if gain == 0 or len(dropped) + cost > cap:
                continue
            score = gain / (cost + 1)
            if score > best_score:
                best, best_score = group, score
        if best is None:
            return Holdout(held, dropped, covered, len(train), len(test))
        held.append(best)
        dropped |= in_train.get(best, set())
        covered |= in_test[best]
        candidates.remove(best)


def write_motif_level(clan_membership: Path, holdout: Holdout, out_dir: Path) -> None:
    """Write the ``motif`` level (the clan membership with dropped train rows relabelled) and its held-out groups."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(clan_membership, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    with open(out_dir / "membership.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, split="dropped") if row["key"] in holdout.dropped else row)
    (out_dir / "held_out_groups.txt").write_text("\n".join(holdout.groups) + "\n")
