# RNA-Type

Can you tell what kind of RNA a sequence is (an mRNA, a tRNA, a given Rfam family) from a frozen model's embedding
alone? This benchmark mean-pools the final hidden states of 90,000 held-out RNAs from
[RIBOSPAN-FM](https://github.com/GAIR-NLP/RIBOSPAN-FM) and scores leave-one-out 10-nearest-neighbour accuracy in
five label spaces. Nothing is trained, so the score measures the embedding itself.

## Quick start

After [installing](../index.md#install), score any carded model ([Models](../models.md)):

```bash
git submodule update --init vendor/RIBOSPAN-FM
riboloop-bench rnatype fetch-rfam --rfam-annotations outputs/rnatype/rfam_annotations.tsv.gz
riboloop-bench rnatype evaluate --model RNA-FM --model-path /path/to/RNA-FM_pretrained.pth \
  --rfam-annotations outputs/rnatype/rfam_annotations.tsv.gz --output-dir outputs/rnatype/RNA-FM
```

The headline is the 10-NN accuracy per label space, in `outputs/rnatype/RNA-FM/rna_type/paper_table.md` next to the rows
reported in the RIBOSPAN-FM paper (arXiv:2608.22849). `evaluate` embeds the 90,000 RNAs in one process, on one GPU (or
the CPU), and reads the embedding width from the model. `--k` overrides a RiboLoop model's loop count, and
`--max-batch-tokens` (default 16,384) sets the batch size. The long-context diagnostic needs a [sharded
run](#sharded-runs-and-the-long-context-diagnostic).

## Data

```bash
riboloop-bench rnatype audit    # checks the pinned commit and each table's size and SHA-256
```

The submodule (commit `898821f`) holds the RNA-type table and a 10,000-transcript mRNA table; `--upstream <dir>`
points a command at another checkout of it. It has only a Git LFS pointer for the Rfam annotations (442 MB), so
`fetch-rfam` downloads and verifies them.

## Sharded runs and the long-context diagnostic

A suite runs several models, and the long-context diagnostic, as numbered *units* (one model, task and shard each)
that can run on separate GPUs:

```bash
riboloop-bench rnatype manifest --suite configs/rnatype/suites/full.yaml \
  --output outputs/rnatype/full.jsonl --resource-plan outputs/rnatype/full-plan.json
for i in $(seq 0 23); do riboloop-bench rnatype run --suite configs/rnatype/suites/full.yaml \
  --manifest outputs/rnatype/full.jsonl --run-dir outputs/rnatype/full --index $i; done
riboloop-bench rnatype aggregate --suite configs/rnatype/suites/full.yaml --manifest outputs/rnatype/full.jsonl \
  --run-dir outputs/rnatype/full --rfam-annotations outputs/rnatype/rfam_annotations.tsv.gz
```

The results are in `outputs/rnatype/full/rna_type/paper_table.md`. Each `run` is one unit, on one GPU or on the CPU
when none is visible. The shipped suites run the two RiboLoop models (`Riboloop-10M-Base` and `Riboloop-100M-Base`,
both at K = 12; [Getting the weights](../models.md#getting-the-weights)), from the Hub or from the local snapshots
named by `RIBOLOOP_10M_MODEL_PATH` and `RIBOLOOP_100M_MODEL_PATH`. To run your own models, see [the next section](#adding-your-model-to-a-suite).

A suite sets the models, shards, batch budgets and group size; `manifest` turns it into numbered units.

| Suite | Units | Group size | |
|---|---:|---:|---|
| `full.yaml` | 24 | 8 | per model: RNA-Type in 8 shards, long context in 4 |
| `rna_type_24x1.yaml` | 24 | 1 | RNA-Type only, 12 shards per model |
| `smoke.yaml` | 4 | 4 | 32 rows, one transcript pair; tests the wiring, cannot be aggregated |

- To run a group of units at once, start one process per GPU with `run --group-index <g>`; each runs unit
  `g × group size + rank`, with the rank from `SLURM_LOCALID` or `LOCAL_RANK`. Give each group as many GPUs as the
  suite's `resources.group_size`. `check-runtime` checks that a machine can load the models.
- Units that ran in separate run directories are gathered into one `--run-dir` with `collect --run-table <tsv>`
  before `aggregate`.
- Every unit records the suite, protocol, upstream commit, model revision and `K`, and `aggregate` refuses a mismatch.

## Outputs

| Path under `--run-dir` (sharded run) or `--output-dir` (`evaluate`) | Content |
|---|---|
| `rna_type/paper_table.{md,csv,json}` | paper rows plus measured rows, labelled `<alias> (K=<k>)` for RiboLoop |
| `rna_type/<model>/metrics.{json,csv}` | accuracy, purity, per-class purity and confusion matrix per label space |
| `rna_type/rfam_mapping.csv` | the best Rfam hit of each RNA, in the RNA-type table's row order |
| `embeddings/<model>/embeddings.npy` | sharded runs only: merged FP32 embeddings in row order (`ids.jsonl` beside it) |
| `long_context/native_capability_table.md` | sharded runs only: the long-context diagnostic, with bootstrap 95% intervals |

## Adding your model to a suite

In a copy of `configs/rnatype/protocol.yaml`, replace the `models:` list with your own entries,
`{card: <alias>, hidden_size: <width>}`; `nucleotide_limit`, `dtype` or `inference_k` override the card. In a copy of
a suite that names your protocol, give every alias a `batch_token_budget` (at least `nucleotide_limit + 2`) and update
`expected_units` and `expected_groups`. A model that reads fewer than 1,000 nt needs `long_context.enabled: false`.

## Details

- **Representation.** Final hidden states at nucleotide positions, mean-pooled, stored as FP32. The shipped
  RiboLoop entries run in bf16 autocast at `K=12`.
  Sequences beyond the model's limit (1,022 nt for RiboLoop) keep their prefix; the original length still picks the
  label space.
- **Metric.** Leave-one-out cosine 10-NN on raw vectors: **accuracy** of the majority vote (ties go to the
  alphabetically first label, as upstream) and **purity**, the share of the 10 neighbours sharing the label.

| Label space | Selection | Rows |
|---|---|---:|
| Overall Biotype | RNA types with at least 20 sequences | 89,955 |
| Functional | housekeeping (rRNA, tRNA, tmRNA), regulatory, coding (mRNA) | 60,892 |
| Regulatory | lncRNA, snoRNA, miRNA, pre_miRNA, siRNA, snRNA, piRNA | 29,895 |
| Long RNA | original length > 1,024 nt, types with at least 20 sequences | 17,130 |
| Rfam | 20 most frequent families of the best Rfam hit (lowest E-value, then higher score) | 33,000 |

- **Long context.** The RIBOSPAN-FM paper's long-context test asks whether a model uses distant parts of a long
  RNA. It needs 1,024 to 10,240 nt, so 1,022-nt models are `N.A.` there; the diagnostic runs the paper's transcript
  pairs and metrics at 512, 768 and 1,000 nt instead: additional context separation (ΔCS, higher is better),
  cross-region same-base similarity (C_cross, lower is better) and relative-distal diffusion (D_distal). The paper
  defines each.
- **Baselines.** The paper rows (`configs/rnatype/baselines/`) are quoted from arXiv:2608.22849, not re-run.

## Tests

```bash
pytest tests/rnatype -m "not gpu and not slow and not upstream"   # CPU
pytest tests/rnatype -m upstream     # needs vendor/RIBOSPAN-FM: data checks and parity with upstream code
```

## Licenses

RIBOSPAN-FM code: Apache-2.0, used as a submodule. The tables are fetched and verified, not included here. Model weights follow each model's card. Cite the RIBOSPAN paper with these results.
