"""Build the RNA-ligand pairs from the HARIBOSS tables and the RCSB mmCIF of each entry.

A pocket is one small-molecule instance with the residues of each RNA chain it touches. Entries with no protein
or DNA and one RNA sequence are kept, and a pair is a sequence with a ligand, labelled with the residues in a
pocket of that ligand and merged by union across chains and structures. :func:`build` writes ``pairs.csv`` and
``sequences.csv``.
"""

from __future__ import annotations

import ast
import gzip
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from riboloop_bench.binding.rna_ligand import read_table
from riboloop_bench.common.io import write_csv

MMCIF_URL = "https://files.rcsb.org/download/{pdb}.cif.gz"
PAIR_COLUMNS = [
    "pair_id",
    "sequence_group",
    "sequence",
    "length",
    "ligand_id",
    "canonical_smiles",
    "ligand_name",
    "binding_label",
    "n_binding",
    "n_structures",
]
SEQUENCE_COLUMNS = ["sequence_group", "sequence", "length", "binding_label", "n_binding", "n_pairs", "ligand_ids"]
# A CIF token: a quoted string, or anything up to white space.
TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+""")


class PocketDroppedError(ValueError):
    """A pocket whose label cannot be placed on its sequence without guessing."""


@dataclass
class MappingStats:
    """What happened to the pocket residues while they were placed on the sequences."""

    checked: int = 0
    agreed: int = 0
    resolved: int = 0
    skipped: int = 0


def literal(text: str) -> Any:
    """Parse the Python literal HARIBOSS writes into its table cells; an empty cell is ``None``."""
    return ast.literal_eval(text) if text else None


def read_loop(path: Path, category: str) -> list[dict[str, str]]:
    """Return the rows of one mmCIF ``loop_`` category, following the CIF quoting and text-block rules."""
    columns: list[str] = []
    values: list[str] = []
    state = 0
    block: list[str] | None = None
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if block is not None:
                if line.startswith(";"):
                    values.append("\n".join(block))
                    block = None
                else:
                    block.append(line.rstrip("\n"))
                continue
            stripped = line.strip()
            if state == 0:
                if stripped.startswith(category + "."):
                    columns.append(stripped.split(".", 1)[1].split()[0])
                    state = 1
                continue
            if state == 1:
                if stripped.startswith(category + "."):
                    columns.append(stripped.split(".", 1)[1].split()[0])
                    continue
                state = 2
            if line.startswith(";"):
                block = [line[1:].rstrip("\n")]
                continue
            if stripped.startswith(("#", "loop_", "_")):
                break
            for token in TOKEN.findall(stripped):
                values.append(token[1:-1] if token[0] in "'\"" and len(token) > 1 else token)
    width = len(columns)
    return [dict(zip(columns, values[i : i + width], strict=True)) for i in range(0, len(values) - width + 1, width)]


def entity_sequences(path: Path) -> dict[str, str]:
    """Return ``{entity id: canonical one-letter sequence}`` from ``_entity_poly``, in its loop or key-value layout."""
    with gzip.open(path, "rt") as handle:
        lines = handle.read().split("\n")
    first = next((i for i, line in enumerate(lines) if line.startswith("_entity_poly.")), None)
    if first is None:
        return {}
    if lines[first - 1].strip() == "loop_":
        return {
            row["entity_id"]: "".join(row.get("pdbx_seq_one_letter_code_can", "").split())
            for row in read_loop(path, "_entity_poly")
        }
    values: dict[str, str] = {}
    i = first
    while i < len(lines) and lines[i].startswith("_entity_poly."):
        key, _, rest = lines[i].partition(" ")
        key, rest = key.split(".", 1)[1], rest.strip()
        if rest:
            values[key] = rest.strip("'\"")
        else:
            i += 1
            if lines[i].startswith(";"):
                block = [lines[i][1:]]
                i += 1
                while not lines[i].startswith(";"):
                    block.append(lines[i])
                    i += 1
                values[key] = "\n".join(block)
            else:
                values[key] = lines[i].strip().strip("'\"")
        i += 1
    return {values["entity_id"]: "".join(values.get("pdbx_seq_one_letter_code_can", "").split())}


def download(pdb: str, cache: Path, retries: int = 3) -> Path:
    """Return the cached mmCIF of one entry, downloading it when missing."""
    path = cache / f"{pdb}.cif.gz"
    if path.is_file() and path.stat().st_size > 0:
        return path
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(MMCIF_URL.format(pdb=pdb.upper()), timeout=120) as response:
                path.write_bytes(response.read())
            return path
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries - 1:
                raise RuntimeError(f"{pdb}: download failed: {error}") from error
            time.sleep(2 * (attempt + 1))
    raise AssertionError


def in_scope(entry: dict[str, str]) -> bool:
    """Whether an entry has no protein and no DNA and all its RNA chains carry one sequence."""
    if entry["composition_label"] != "RNA":
        return False
    return len(set(literal(entry["RNA_chain_sequences"]).values())) == 1


def observed_positions(scheme: list[dict[str, str]], chain: str) -> list[dict[str, str]]:
    """Return the scheme rows of every observed position of one author chain, in sequence order."""
    rows = [row for row in scheme if row["pdb_strand_id"] == chain and row.get("pdb_mon_id", "?") != "?"]
    rows.sort(key=lambda row: int(row["seq_id"]))
    return rows


def find_chain(scheme: list[dict[str, str]], name: str, sequence: str) -> tuple[str, list[dict[str, str]]] | None:
    """Return the sequence and observed positions of the author chain behind a HARIBOSS name such as ``A/A``.

    A trailing ``X`` that is no polymer position (the ligand sharing the chain id) is dropped when that makes the
    lengths agree.
    """
    for trimmed in dict.fromkeys((sequence, sequence.removesuffix("X"))):
        for candidate in dict.fromkeys(reversed(name.split("/"))):
            rows = observed_positions(scheme, candidate)
            if len(rows) == len(trimmed):
                return trimmed, rows
    return None


def resolve_letters(sequence: str, rows: list[dict[str, str]], canonical: dict[str, str]) -> str:
    """Replace each ``X`` of a HARIBOSS sequence by the parent letter of the RCSB canonical sequence, else ``N``."""
    letters = []
    for letter, row in zip(sequence, rows, strict=True):
        if letter == "X":
            entity = canonical.get(row["entity_id"], "")
            index = int(row["seq_id"]) - 1
            letter = entity[index] if 0 <= index < len(entity) and entity[index] in "ACGU" else "N"
        letters.append(letter)
    return "".join(letters)


def pocket_label(
    pocket: dict[str, str], scheme: list[dict[str, str]], canonical: dict[str, str], stats: MappingStats
) -> tuple[str, set[int]]:
    """Return the sequence of a pocket's RNA and the positions of it that lie in the pocket.

    Raises:
        PocketDroppedError: If the label cannot be placed on the sequence without guessing.
    """
    sequences = literal(pocket["RNA_chains_seq"])
    indices = literal(pocket["pocket_residues_idx"])
    letters = literal(pocket["pocket_residues"])
    marked: set[int] = set()
    sequence = final = ""
    for name in literal(pocket["RNA_chains"]):
        found = find_chain(scheme, name, sequences[name])
        if found is None:
            raise PocketDroppedError(f"chain {name}: no author chain with {len(sequences[name])} observed positions")
        trimmed, rows = found
        if sequence and trimmed != sequence:
            raise PocketDroppedError(f"chain {name}: the claimed chains differ in sequence")
        sequence = trimmed
        final = resolve_letters(trimmed, rows, canonical)
        by_number: dict[str, list[int]] = defaultdict(list)
        for position, row in enumerate(rows):
            by_number[row["pdb_seq_num"]].append(position)
        numbers = literal(indices[name])
        if len(numbers) != len(letters[name]):
            raise PocketDroppedError(f"chain {name}: residue numbers and letters differ in length")
        for number, letter in zip(numbers, letters[name], strict=True):
            hits = by_number.get(str(number), [])
            if len(hits) > 1:
                hits = [position for position in hits if sequence[position] == letter]
                if len(hits) != 1:
                    raise PocketDroppedError(f"chain {name}: residue {number} matches several positions")
                stats.resolved += 1
            if not hits:
                stats.skipped += 1
                continue
            stats.checked += 1
            stats.agreed += sequence[hits[0]] == letter
            marked.add(hits[0])
    if not marked:
        raise PocketDroppedError("no pocket residue is a polymer position")
    return final, marked


def build_pairs(
    pockets: list[dict[str, str]],
    compounds: dict[str, dict[str, str]],
    schemes: dict[str, list[dict[str, str]]],
    canonical: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], MappingStats]:
    """Return the pairs sorted by ``pair_id``, the dropped pockets with the reason, and the mapping statistics."""
    merged: dict[tuple[str, str], dict[str, set[Any]]] = {}
    dropped: list[tuple[str, str, str]] = []
    stats = MappingStats()
    for pocket in pockets:
        pdb, ligand = pocket["pdb"], pocket["lig_3id"]
        try:
            sequence, marked = pocket_label(pocket, schemes[pdb], canonical[pdb], stats)
        except PocketDroppedError as error:
            dropped.append((pdb, pocket["lig_id"], str(error)))
            continue
        slot = merged.setdefault((sequence, ligand), {"ids": set(), "marked": set()})
        slot["ids"].add(f"{pdb}_{ligand}")
        slot["marked"] |= marked

    rows: list[dict[str, Any]] = []
    for (sequence, ligand), slot in merged.items():
        label = "".join("1" if position in slot["marked"] else "0" for position in range(len(sequence)))
        info = compounds.get(ligand, {})
        rows.append(
            {
                "pair_id": ";".join(sorted(slot["ids"])),
                "sequence": sequence,
                "length": len(sequence),
                "ligand_id": ligand,
                "canonical_smiles": info.get("canonical_smiles", ""),
                "ligand_name": info.get("iupac_name", ""),
                "binding_label": label,
                "n_binding": label.count("1"),
                "n_structures": len(slot["ids"]),
            }
        )
    rows.sort(key=lambda row: row["pair_id"])
    group_of: dict[str, int] = {}
    for row in rows:
        row["sequence_group"] = group_of.setdefault(row["sequence"], len(group_of))
    return rows, dropped, stats


def sequence_table(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one row per sequence with the labels of all its ligands merged by union."""
    by_group: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        by_group[int(row["sequence_group"])].append(row)
    rows = []
    for group in sorted(by_group):
        members = by_group[group]
        length = len(members[0]["sequence"])
        label = "".join("1" if any(m["binding_label"][i] == "1" for m in members) else "0" for i in range(length))
        rows.append(
            {
                "sequence_group": group,
                "sequence": members[0]["sequence"],
                "length": length,
                "binding_label": label,
                "n_binding": label.count("1"),
                "n_pairs": len(members),
                "ligand_ids": ";".join(sorted({m["ligand_id"] for m in members})),
            }
        )
    return rows


def build(hariboss: Path, compounds: Path, structures: Path, out: Path) -> None:
    """Write ``pairs.csv`` and ``sequences.csv`` into ``out`` and print what was kept and dropped.

    Args:
        hariboss: Checkout of COSBlab/HARIBOSS-data (``hariboss_df.csv``, ``hariboss_lig_df.csv``).
        compounds: The HARIBOSS compounds table (SMILES and names).
        structures: Directory caching the RCSB mmCIF files; missing ones are downloaded.
        out: Output directory.
    """
    entries = {row["pdb"]: row for row in read_table(hariboss / "hariboss_df.csv")}
    kept = {pdb for pdb, entry in entries.items() if in_scope(entry)}
    pockets = [row for row in read_table(hariboss / "hariboss_lig_df.csv") if row["pdb"] in kept]
    by_id = {row["id"]: row for row in read_table(compounds)}
    print(f"{len(kept)} entries and {len(pockets)} pockets in scope", flush=True)

    structures.mkdir(parents=True, exist_ok=True)
    schemes: dict[str, list[dict[str, str]]] = {}
    canonical: dict[str, dict[str, str]] = {}
    for number, pdb in enumerate(sorted(kept), 1):
        path = download(pdb, structures)
        schemes[pdb] = read_loop(path, "_pdbx_poly_seq_scheme")
        canonical[pdb] = entity_sequences(path)
        if number % 50 == 0 or number == len(kept):
            print(f"  structures {number}/{len(kept)}", flush=True)

    pairs, dropped, stats = build_pairs(pockets, by_id, schemes, canonical)
    write_csv(out / "pairs.csv", pairs, PAIR_COLUMNS)
    write_csv(out / "sequences.csv", sequence_table(pairs), SEQUENCE_COLUMNS)
    print(
        f"{len(pairs)} pairs, {len({row['sequence'] for row in pairs})} sequences, "
        f"{len({row['ligand_id'] for row in pairs})} ligands"
    )
    print(f"{len(dropped)} pockets dropped: {dict(Counter(reason for _, _, reason in dropped))}")
    print(
        f"pocket letter equals the sequence letter at the mapped position: {stats.agreed}/{stats.checked}; "
        f"{stats.resolved} numbers resolved by letter, {stats.skipped} outside the polymer skipped"
    )
    print(f"Wrote {out}/pairs.csv and sequences.csv")
