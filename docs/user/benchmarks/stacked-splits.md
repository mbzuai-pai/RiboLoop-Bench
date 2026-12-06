# Stacked 2D splits

The [RNA-LLM Folding](folding.md) test sets share a lot with their training sets: similar sequences, the same Rfam
families. These two splits of the pooled Folding data (22,887 RNAs) keep test RNAs apart from train and valid RNAs by
sequence similarity, Rfam family and Rfam clan (`clan`), and `motif` also holds RNA 3D motif groups out of training. A
model whose frozen embeddings keep their Folding score on them carries structure to RNAs unlike any it was trained on.

## Quick start

Embed ArchiveII, bpRNA and PDB-RNA as in the [Folding Quick start](folding.md#quick-start), then run the commands
below with the same `MODEL`.

```bash
MODEL=RNA-FM
riboloop-bench folding campaign --tracks stacked --models $MODEL --task-index 0 --num-tasks 1 \
  --run-dir runs/folding-stacked
riboloop-bench folding summarize --tracks stacked --models $MODEL --run-dir runs/folding-stacked \
  --output-dir runs/folding-stacked/summary
```

The result is `runs/folding-stacked/summary/stacked_leaderboard.csv`: one median F1 per level. The paper has no
scores on these splits, so the board ranks only the models you ran.

## Data

`configs/folding/stacked_splits_data/splits.csv` has one row per RNA: `key` (`<dataset>__<id>`), `dataset`, `id`,
`length`, the released partition, the best Rfam hit and clan, `clan_split` and `motif_split` (`train`, `valid`,
`test`, or `dropped` at `motif`) and `clan_component`. It holds IDs and labels only; the sequences come from the
Folding checkout.

- **`clan`** applies three rules at once. *Sequence:* an RNA stays with every RNA that MMseqs2 flags as similar
  (identity at least 0.3 and query and target coverage at least 0.8) or that BLASTN links to it (a hit covering at
  least half of the shorter sequence). *Family:* RNAs of the same Rfam family stay together. *Clan:* RNAs of
  families of the same Rfam clan stay together. Linked RNAs form components, and every component goes whole to one
  partition.
- **`motif`** is `clan` with RNA 3D Motif Atlas groups held out of train and valid: train and valid RNAs that carry
  one are `dropped`, and the test RNAs are the same as in `clan`.

| Level | Train | Valid | Test | Dropped |
|---|---:|---:|---:|---:|
| `clan` | 16,021 | 2,289 | 4,577 | 0 |
| `motif` | 12,840 | 1,812 | 4,577 | 3,658 |

Share of RNAs that still overlap with the RNAs before them: `test` with train and valid, `valid` with train.

| Level | Partition | MMseqs2 hit | BLASTN hit | Family in train | Clan in train | Unseen motif | All motifs unseen |
|---|---|---:|---:|---:|---:|---:|---:|
| `clan` | `test` | 0.0% | 0.8% | 0.0% | 0.0% | 0.3% | 0.0% |
| `clan` | `valid` | 0.0% | 1.1% | 0.0% | 0.0% | 0.3% | 0.0% |
| `motif` | `test` | 0.0% | 0.7% | 0.0% | 0.0% | 22.8% | 6.7% |
| `motif` | `valid` | 0.0% | 0.9% | 0.0% | 0.0% | 0.6% | 0.1% |

The overlap is near zero, not guaranteed zero: it is what remains under the rules above and a fresh search. The last
two columns are novelty, not leakage. A motif is a hairpin or internal loop whose sequence exactly matches an Atlas
instance, so it comes from the secondary structure and not from 3D, and RNAs with no match count in neither column.
`unseen_motif` is the share of RNAs with at least one matched group absent from train and valid, `all_motifs_unseen`
the share whose matched groups are all absent. bpRNA provides 99% of the test RNAs.

## Running

- The units are `stacked-clan` and `stacked-motif`; run one with `riboloop-bench folding unit --unit stacked-clan`.
  Each trains the Folding head on `train` and `valid` and tests on `test`, with the
  [Folding protocol](folding.md#details).
- The first stacked unit of a model links its three embedding files into `<name>_Pooled.h5`; no new embedding run is
  needed. A unit stops before training if any of its IDs is missing from that file, because upstream would give it
  an all-zero embedding.
- Keep a separate `--run-dir` for the stacked units (`riboloop-bench analysis verify-folding` expects exactly 16
  heads per model). A unit refuses to retrain if the split table changed since it ran.
- `--stacked-splits PATH` (or `RIBOLOOP_STACKED_SPLITS`) selects another split table, such as one you
  [rebuilt](#rebuilding-the-splits).

## Rebuilding the splits

You need MMseqs2, Infernal (`cmscan`) and BLAST+ on `PATH`, `bpRNA.pl` (passed with `--bprna`) with its Perl modules on
`PERL5LIB`, plus Rfam 15.1 (`Rfam.cm`, pressed with `cmpress`, and `Rfam.clanin`) and the RNA 3D Motif Atlas 4.14
(`HL_current.json` and `IL_current.json` in `motif_atlas/`). The download links and every threshold are in the recipe
`configs/folding/stacked_splits.yaml` (every step's `--config` selects another); newer Rfam or Atlas releases give other
splits.

```bash
S() { riboloop-bench splits "$@"; }; W=work/stacked; DATA=vendor/rna-llm-folding/data
S pool --data-dir $DATA --output-dir $W/input
for chunk in $W/input/chunks/*.fasta; do S scan-rfam --cm Rfam.cm --fasta $chunk --output-dir $W/cmscans; done
S rescan-list --pool-dir $W/input --tbl-dir $W/cmscans --output $W/input/nohits.fasta
S scan-rfam --cm Rfam.cm --fasta $W/input/nohits.fasta --output-dir $W/cmscans --threads 16 --max
S blast --fasta $W/input/all.fasta --output-dir $W/blast
S mmseqs --pool-dir $W/input --output-dir $W/mmseqs
S bpseq --data-dir $DATA --output-dir $W/bpseq
S bprna --bprna /path/to/bpRNA.pl --bpseq-dir $W/bpseq --output-dir $W/st
S motifs --pool-dir $W/input --st-dir $W/st --atlas-dir motif_atlas --output-dir $W/motifs
: > $W/links.tsv
while true; do  # until `evaluate` flags no test sequence
  S split --pool-dir $W/input --data-dir $DATA --tbl-dir $W/cmscans --blast $W/blast/all_vs_all.tsv \
    --mmseqs-hits $W/mmseqs/mmseqs_hits.tsv --clanin Rfam.clanin --links $W/links.tsv --output-dir $W/levels
  S holdout --levels-dir $W/levels --structures $W/motifs/structures.tsv
  S evaluate --levels-dir $W/levels --pool-dir $W/input --blast $W/blast/all_vs_all.tsv \
    --structures $W/motifs/structures.tsv --work-dir $W/eval_work
  [ -s $W/levels/flagged_pairs.tsv ] || break
  cat $W/levels/flagged_pairs.tsv >> $W/links.tsv
done
S table --levels-dir $W/levels --data-dir $DATA --output $W/splits.csv
```

The Rfam scan is the slow step (about an hour per chunk on 4 CPUs), and `mmseqs` writes a table of several GB; run
both as separate jobs. `split` joins the sequences that BLASTN or the MMseqs2 criterion links, then the Rfam families
and clans, and places each component whole, largest first, in the partition furthest below its target (70/10/20).
`holdout` drops the train and valid RNAs that carry the held-out Motif Atlas groups (at most 20% of them, the recipe's
`motif.train_budget`; `--budget` overrides it). `evaluate` searches test against train and valid again; a test
sequence it still flags is linked to its hit by the next `split`. `table` checks the partition sizes, that no
component spans partitions and that no family or clan is shared, and writes the table that `--stacked-splits` takes.

The released splits are `configs/folding/stacked_splits_data/splits.csv`; the same inputs and recipe rebuild them. A
repeated MMseqs2 search can differ in a pair or two, so `evaluate` is what confirms a rebuild.

## Outputs

| Path | Content |
|---|---|
| `<run-dir>/<name>/stacked-<level>/` | Partitions (IDs `<dataset>__<id>`), `weights.pmt`, `preds_test.csv`, upstream logs |
| `<output-dir>/stacked_per_rna_scores.csv`, `stacked_leaderboard.csv` | Per-RNA F1 and the per-level board, tracks `Stacked-<level>` |
| `$W/levels/<level>/`, `$W/levels/summary.json` | `membership.tsv` per level (and `held_out_groups.txt` at `motif`); sizes and overlap |
| `$W/levels/flagged_pairs.tsv` | The test sequences `evaluate` still flags, with their hits |
| `$W/splits.csv` | The split table, in the format of `configs/folding/stacked_splits_data/splits.csv` |

## Tests

`pytest tests/folding/test_stacked_splits.py` checks the external-program steps with stand-in programs, the pool, split
and table steps and the pooled embedding file. The full rebuild is not part of the tests.

## Sources

`splits.csv` holds IDs, lengths, labels and Rfam annotations, no sequences or structures; the Folding tables are
fetched, never redistributed. Cite the Folding paper and Rfam, the RNA 3D Motif Atlas and bpRNA (Danaee et al., 2018).
