# BindingBench

BindingBench asks which residues of an RNA touch a given small molecule. It ships 435 RNA–ligand pairs, each with
a 0/1 label per residue, and three train/valid/test splits that keep related RNAs, the same ligand, or both out of
the test set. This release is the dataset and the splits; a readout and metric are planned.

## Quick start

The tables ship in the repository, in `configs/binding/rna_ligand/`; no GPU or download needed:

```python
import csv

from riboloop_bench.binding import data_dir


def read(name):
    with open(data_dir() / name, newline="") as handle:
        return list(csv.DictReader(handle))


pairs = {row["pair_id"]: row for row in read("pairs.csv")}
split = read("split_sequence_70_10_20.csv")
train = [pairs[row["pair_id"]] for row in split if row["split"] == "train"]
assert all(len(pair["sequence"]) == len(pair["binding_label"]) for pair in train)
```

`data_dir()` is `configs/binding/rna_ligand/`, or the folder named by `RIBOLOOP_RNA_LIGAND_DIR`.

## Data

435 pairs of 252 sequences (6 to 2,766 nt, median 50) and 215 ligands. A pair is one RNA sequence, one ligand and a
`binding_label` string with `1` at each residue in a pocket of that ligand (12 residues at the median, 30% of the
sequence on average).

| File | Content |
|---|---|
| `pairs.csv` | One row per pair: `pair_id`, `sequence_group`, `sequence`, `length`, `ligand_id`, `canonical_smiles`, `ligand_name`, `binding_label`, `n_binding`, `n_structures` |
| `sequences.csv` | One row per sequence, the labels of all its ligands merged, for a model that ignores the ligand |
| `clusters.csv` | The homology cluster of each sequence (134 clusters) |
| `blast_hits.csv` | The 1,082 all-vs-all BLASTN hits behind the clusters, for other thresholds |
| `split_{sequence,ligand,sequence_ligand}_70_10_20.csv` | The three splits: `pair_id`, `sequence_group`, `ligand_id`, `split`, `component` |

`pair_id` is `pdbid_ligandid`; a pair seen in several structures lists them all, joined by `;`. Identical sequences
share a `sequence_group`. Sequences use A, C, G, U, and `N` for an unknown residue.

## Splits

Each split is 70/10/20 (305/43/87 pairs). Pairs that a split must keep together are joined into groups, and whole
groups go to the partition furthest below its target, largest first.

- `sequence`: homologous RNAs stay together (BLASTN, at least 30% identity over at least 80% of the shorter
  sequence). Test RNAs are new; ligands repeat.
- `ligand`: pairs with the same ligand stay together. Test ligands are new; RNAs repeat.
- `sequence_ligand`: both rules. Neither RNA nor ligand is shared with train, but one group holds 240 pairs (55%),
  so train is mostly that group.

`riboloop-bench binding split` prints each partition's size and how many of its pairs share a sequence, a homolog
or a ligand with train.

## How the pairs were built

The pockets come from [HARIBOSS](https://github.com/COSBlab/HARIBOSS-data) (the 2026-10-15 update): the RNA
residues near each bound small molecule (about 6 Å). Only entries with RNA alone, all chains of one sequence, are
kept (484 of 2,133). Residues are placed with the RCSB mmCIF numbering, and all 8,818 pocket letters match the
sequence; a residue HARIBOSS writes as `X` takes its parent letter from RCSB (a 5′ GTP is G), else `N`. One
sequence with one ligand is one pair across chains and structures, and a residue binds if any of them shows it.
HARIBOSS lists no ions; spermine, HEPES and polyethylene glycol stay (33 pairs).

## Rebuilding the tables

Each command writes into `--output-dir`; `blast` and `split` read `--data-dir` (default: the shipped tables). The
shipped tables change only if `--output-dir` names their folder.

```bash
# the released splits from the shipped tables
riboloop-bench binding split --output-dir work/splits                # clusters.csv and the three splits
diff -r configs/binding/rna_ligand work/splits | grep -v '^Only in'  # no output: identical
# everything from HARIBOSS, in order
W=work/rna_ligand
riboloop-bench binding build-pairs --output-dir $W \
  --hariboss HARIBOSS-data --compounds compounds.csv --structures mmcif   # pairs.csv, sequences.csv
riboloop-bench binding blast --data-dir $W --output-dir $W                # blast_hits.csv; needs BLAST+ on PATH
riboloop-bench binding split --data-dir $W --output-dir $W
```

`build-pairs` needs a HARIBOSS-data
checkout (`git -C HARIBOSS-data checkout 7cf281b` for the release), the compound table
(`curl -L "https://hariboss.pasteur.cloud/compounds/?format=csv" -o compounds.csv`) and network access; it caches the
mmCIF files in `--structures`. HARIBOSS and RCSB change over time, so later inputs give other pairs; the release used
compounds and structures retrieved on 2026-10-27 and BLAST+ 2.10.1. The full recipe is
`configs/binding/rna_ligand.yaml`.

## Tests

```bash
pytest tests/binding -m "not slow and not gpu and not upstream"    # make test-binding
```

They check that `split` rewrites the released files byte for byte, the split rules and released tables, and the
HARIBOSS and BLASTN steps on small local inputs (no network, no BLAST+). All run on CPU.

## Sources

Pocket residues, ligand identifiers, SMILES and names come from HARIBOSS; please cite
Panei et al., *Bioinformatics* 38(17):4185 (2022). Sequences and numbering come from the RCSB PDB.
