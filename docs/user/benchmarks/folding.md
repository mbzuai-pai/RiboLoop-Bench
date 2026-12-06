# RNA-LLM Folding

RNA-LLM Folding asks how much RNA secondary structure a model's frozen per-nucleotide embeddings contain. A small
2D convolutional head is trained on the frozen states to predict base pairs; the model itself never changes. The
data, splits, head and scoring are those of Zablocki et al. (2025), so your scores rank directly against the
per-RNA scores the paper released.

## Quick start

One GPU, one model (RNA-FM here; [Getting the weights](../models.md#getting-the-weights)), the five standard tracks
(the [stacked splits](stacked-splits.md) have their own guide):

```bash
riboloop-bench folding fetch        # clone the benchmark into vendor/rna-llm-folding and patch it
MODEL=RNA-FM
for dataset in ArchiveII bpRNA PDB-RNA; do
  riboloop-bench folding extract --model $MODEL --model-path /path/to/RNA-FM_pretrained.pth \
    --input vendor/rna-llm-folding/data/$dataset.csv \
    --output vendor/rna-llm-folding/data/embeddings/${MODEL}_$dataset.h5
done
riboloop-bench folding campaign --models $MODEL --task-index 0 --num-tasks 1 --run-dir runs/folding
riboloop-bench folding summarize --models $MODEL --run-dir runs/folding --output-dir runs/folding/summary
```

The headline numbers are the `median_F1` column of your model's rows in
`runs/folding/summary/leaderboard.csv`, ranked against the paper's models on each track.

## Data

`fetch` clones [sinc-lab/rna-llm-folding](https://github.com/sinc-lab/rna-llm-folding) at commit `278f5e3` into
`vendor/rna-llm-folding/` (git-ignored) and applies `patches/rna-llm-folding/`, which add `--seed` and
`--require_gpu` to the train and test scripts. Running it again is safe; `fetch --verify` only verifies the checkout.
`RIBOLOOP_FOLDING_UPSTREAM` moves the checkout and `RIBOLOOP_FOLDING_UPSTREAM_URL` clones from a mirror.

| Track | Train | Test |
|---|---|---|
| ArchiveII, random | the released 5 folds | 3,864 RNAs over the five folds |
| ArchiveII, cross-family | all but one of 9 families | the held-out family |
| bpRNA | TR0 + VL0, 12,114 RNAs | TS0, 1,305 RNAs |
| bpRNA-new | the bpRNA head | 5,401 RNAs |
| PDB-RNA | 141 RNAs | 62 RNAs |

That is 16 heads per model. The longest RNA has 510 nucleotides, so nothing is cropped. The
[Stacked 2D splits](stacked-splits.md) add two stricter splits of the same sequences.

## Running at full scale

- **Units.** Each head is a unit: `archiveii-kfold` (`--fold 0`-`4`), `archiveii-famfold` (`--fold` one of `5s`,
  `tmRNA`, `tRNA`, `srp`, `grp1`, `RNaseP`, `23s`, `telomerase`, `16s`), `bprna` and `pdb-rna`.
  `riboloop-bench folding unit` runs one; `campaign` spreads all of them over `--num-tasks` independent GPU tasks
  (for example a scheduler array, `--task-index $TASK_ID`) and `--dry-run` lists a task's units.
- **Resuming.** A unit reuses finished weights and predictions, so a rerun resumes it. Give smoke runs (for example
  `unit --unit pdb-rna --epochs 1`) their own `--run-dir`.
- **GPU.** `extract`, `unit` and `campaign` refuse to run without a GPU; `--no-require-gpu` lets them fall back to
  CPU, which is slow but fine for smoke runs.

## Adding your model

Add a card ([Models](../models.md)) and run the Quick start with its alias. `extract` computes in float32 unless you
pass `--precision bfloat16`, which the Fairseq models (ERNIE-RNA, HydraRNA) need. It refuses RNAs longer than the
card's context, resumes an interrupted file and checks the finished one. Weights download from the Hugging Face Hub
unless `HF_HUB_OFFLINE=1`. Upstream silently gives an all-zero embedding to any ID it cannot find, so check files you
made another way:

```bash
riboloop-bench folding verify --input vendor/rna-llm-folding/data/PDB-RNA.csv \
  --embeddings vendor/rna-llm-folding/data/embeddings/MyModel_PDB-RNA.h5 --hidden-size 640
```

## Outputs

| Path | Content |
|---|---|
| `<upstream>/data/embeddings/<name>_<dataset>.h5` | One float32 `(length, hidden)` dataset per RNA ID; the heads read only this folder |
| `<run-dir>/<name>/<unit>[/fold-<fold>]/` | `partitions/*.csv`, `weights.pmt`, `preds_<partition>.csv`, upstream's `log.txt` and `metrics.csv` |
| `<output-dir>/per_rna_scores.csv`, `archiveii_family_scores.csv` | Per-RNA recall, precision and F1 |
| `<output-dir>/leaderboard.csv`, `archiveii_family_leaderboard.csv` | `n`, `median_F1`, `mean_F1`, `source` (`paper` or `this run`) and `rank` per track or family |

## Details

- **Metric.** Strict per-RNA F1 of exact base-pair matches; an RNA with no reference and no predicted pairs scores 1.
  A track's number is the median over its RNAs. Cross-family results are one median per family; summaries quote
  their unweighted mean over the nine families (LOFO, leave one family out; see
  [result analysis](../analysis.md#folding-table)).
- **Head and training.** The released code: 2D ResNet head, Adam at `1e-4` with its `LinearLR` schedule, batch 4,
  exactly 15 epochs with no validation-based selection, two-logit cross-entropy with class weights `[0.1, 1.0]`.
  Where the paper's text differs from its code (it describes binary cross-entropy), the code is followed.
- **Software.** Everything runs in the main environment ([Install](../index.md#install)), with PyTorch 2.7.1 where
  upstream pins 2.3; the embeddings are identical under both.

## Tests

```bash
pytest tests/folding -m "not gpu and not slow and not upstream"   # CPU tests (make test-folding)
pytest tests/folding -m upstream                                  # needs the fetched checkout
```

The `upstream` tests reproduce the released partition sizes and paper medians and train one head on CPU.

## Licenses

`sinc-lab/rna-llm-folding` (code, data and results) is fetched for local use and not included here. The data come
from ArchiveII, bpRNA and the PDB; cite them with the benchmark. GB.RNA and AIDO.RNA weights are under
the GenBio AI Community License (see their model cards); RIBOSPAN-FM is Apache-2.0 and RIBOSPAN weights are under a
non-commercial license. See `THIRD_PARTY_NOTICES.md` for the others. Cite
the benchmark as:

> L. I. Zablocki, L. A. Bugnon, M. Gerard, L. Di Persia, G. Stegmayer, D. H. Milone. Comprehensive benchmarking of
> large language models for RNA secondary structure prediction. *Briefings in Bioinformatics* 26(2):bbaf137, 2025.
> <https://doi.org/10.1093/bib/bbaf137>
