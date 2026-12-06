# RNA-Scope

RNA-Scope asks how much a frozen RNA model knows about what an RNA *does*: where an mRNA goes in the cell,
which class an ncRNA belongs to, whether a protein binds it, how well a guide RNA cuts. The model is never
updated. Each RNA is encoded once and its embedding is saved to a cache file; the small head released by
[RNA-Scope](https://anonymous.4open.science/r/RNAscope) (an MLP, or a CNN or ResNet) is then trained on the cached
embeddings, and the score is that head's test metric. Higher scores mean the embeddings carry more of the task's
signal. Any model with a card ([Models](../models.md)) can be run.

## Quick start

Once, build the corrected RNA-Scope source and a checked view of the official data ([Data](#data)). Download
`RNAscope_all_datasets.zip` from the [RNA-Scope release](https://anonymous.4open.science/r/RNAscope) and extract
it. The source archive is optional: without `--archive`, `fetch_upstream.py` downloads the source files.

```bash
python scripts/rnascope/fetch_upstream.py   # or, with the source archive: --archive RNAscope.zip
riboloop-bench rnascope prepare --source <extracted RNAscope_all_datasets> --data-dir data/rnascope \
  --dataset-manifest data/rnascope-manifest.json --archive RNAscope_all_datasets.zip
```

Then, for one model (one GPU; `--model` is any alias in [Models](../models.md)):

```bash
riboloop-bench rnascope cache-pooled --model RNA-FM --model-path /path/to/RNA-FM_pretrained.pth \
  --data-dir data/rnascope --output outputs/rnascope/pooled/RNA-FM.h5
CUDA_VISIBLE_DEVICES=0 riboloop-bench rnascope run-cached-pool --models RNA-FM \
  --cache-dir outputs/rnascope/pooled --data-dir data/rnascope --run-dir outputs/rnascope/mlp
riboloop-bench rnascope aggregate-cached --models RNA-FM --run-dir outputs/rnascope/mlp --data-dir data/rnascope
```

The first command embeds tasks 0–5, the second trains the released MLP on each, and the third writes
`outputs/rnascope/mlp/summary/metrics.csv`, one row per task, split, subset and metric. A task's headline score is
the test value of its selection metric ([Tasks](#tasks)). Every command has `--help`.

## Data

| Archive | Size, SHA-256 | Where it goes |
|---|---|---|
| Source `RNAscope.zip` (loaders, heads, trainers) | `0b4896fb…bc8c2` | `fetch_upstream.py` corrects it and writes the git-ignored `vendor/rnascope-upstream/` |
| Datasets `RNAscope_all_datasets.zip` | 478,525,004 bytes, `f79cb8e2…b03fc` | extract it unchanged; `prepare` links it into a view |

Both come from the [RNA-Scope release](https://anonymous.4open.science/r/RNAscope); full digests are in
`configs/rnascope/RNASCOPE_SNAPSHOT.json` and `configs/rnascope/data/rnascope-official.yaml`. `fetch_upstream.py`
uses only the standard library, so it runs before the package is [installed](../index.md#install); without
`--archive` it downloads the files one by one, and `--verify` re-checks an existing tree. To keep the source
elsewhere, set `RIBOLOOP_RNASCOPE_UPSTREAM` or pass `--upstream` to each command.

`prepare` changes no file: it checks all 44 files of the extracted archive against the recorded checksums and
records them in `--dataset-manifest`; `prepare --verify` repeats the check. LMDB `lock.mdb` files are left out of the
checksum because opening the database changes them.

## Tasks

The benchmark covers the 9 RNA-Scope tasks that score a whole RNA, in 31 data files addressed by index:

| Index | Task | Output | Selection metric |
|---|---|---|---|
| 0 | mRNA subcellular localisation | 6 labels | macro F1 |
| 1 | ncRNA category | 13 classes | accuracy |
| 2, 3 | binding affinity (GFP, NELF) | regression | Spearman |
| 4 | miRNA subcellular localisation | 4 labels | subset accuracy |
| 5 | gRNA efficiency | regression | Spearman |
| 6 | polyadenylation signal | 2 classes | accuracy |
| 7 | splicing event | 4 classes | macro F1 |
| 8 | coding potential | 2 classes | accuracy |
| 9–30 | binary RBP binding, 22 files | 2 classes | macro F1 |

RNA-Scope's other six tasks (ribosome loading, splicing site, systematic binding ranking and the three structure
tasks) are not included.

## Running at full scale

**More tasks.** `cache-pooled --task-indices 0 1 … 30` puts several tasks in one cache file. `run-cached-pool` trains
every model × task, `--per-gpu` at a time on each GPU in `CUDA_VISIBLE_DEVICES`, and skips finished ones.
`--cache-dir` takes several folders, searched in order for a task's cache: `<model>/task-<i>.h5`, then `<model>.h5`.

**CNN and ResNet heads.** They read one embedding per nucleotide instead of one per RNA, so they need a
per-nucleotide cache for each task, which can be very large for long-sequence tasks. `aggregate-cached` reads results
from `<run-dir>/outputs/<model>/task-<i>/`, so write them there:

```bash
riboloop-bench rnascope cache-tokens --model RNA-FM --model-path /path/to/RNA-FM_pretrained.pth \
  --data-dir data/rnascope --task-index 1 --pooled-reference outputs/rnascope/pooled/RNA-FM.h5 \
  --output outputs/rnascope/tokens/RNA-FM-task-1.h5
riboloop-bench rnascope run-cached --head CNN --cache outputs/rnascope/tokens/RNA-FM-task-1.h5 --model RNA-FM \
  --task-index 1 --data-dir data/rnascope --output-dir outputs/rnascope/cnn/outputs/RNA-FM/task-1
riboloop-bench rnascope aggregate-cached --head CNN --models RNA-FM --task-indices 1 \
  --run-dir outputs/rnascope/cnn --data-dir data/rnascope
```

## Outputs

| Path | Content |
|---|---|
| pooled cache `<model>.h5` | attributes `model`, `max_length`, `k`; per task file, the cropped `sequence`s and `pooled` FP32 vectors in released row order. `<model>.pilot.csv` beside it holds training-speed timings from a short pilot, not scores |
| `run-cached` folder | `config.yaml`, `training.log`, `checkpoints/{best,latest}.pt`, one `<split>[-<subset>].npz` of predictions per evaluation group, `results.csv` |
| `<run-dir>/summary/metrics.csv` | every checked `results.csv` row: `split`, `subset`, `metric`, `value`, `n`, `source`, `model`, `task`, `seed`, `best_epoch`, `max_length` (+ `head`) |

## Adding your model

Add a card to `configs/models.yaml` (or to your own file, passed with `--models-file`), build its pooled cache with
`cache-pooled --model <alias>`, and pass the alias to `--models`. See [Models](../models.md).

## Details

- **Selection.** Test metrics come from the best validation epoch (saved as `best.pt`), never the last one.
  Training stops after 400 epochs or after 11 validation epochs without improvement, the released rule.
- **Context.** Every input is cut to its first 1,022 nucleotides, or to the model's own limit if that is shorter
  (`nucleotide_limit` on its card: 510 for RNAErnie, 512 for structRFM). Caches are built from batches of
  equal-length sequences, so no padding enters the model. RiboLoop models run at their card's loop count.
- **Metrics.** Regression labels keep the released two-decimal rounding. mRNA localisation thresholds
  `sigmoid > 0.5`; miRNA localisation thresholds raw logits at 0.5, as released. Polyadenylation, splicing event
  and coding potential train and validate on human data and test per species; gRNA tests on five cohorts, plus
  the 162-record Shkumatava cohort marked `supplement`. Every metric is recomputed from the best head's predictions
  and must match the trainer's own log.
- **Corrections.** The fetched source is patched to fix three bugs (`patches/rnascope/README.md`): the ncRNA
  trainer asked for a `vali` split that the data names `validation`; ten trainers kept the *worst* validation epoch
  instead of the best; and mRNA localisation applied `argmax` to multilabel predictions. The patches also make every
  trainer save `best.pt` and a resumable `latest.pt`.

## Tests

```bash
pytest tests/rnascope -m "not gpu and not slow and not upstream"   # CPU, no RNA-Scope source needed
pytest tests/rnascope -m upstream                                  # needs the fetched source
RIBOLOOP_RNASCOPE_ARCHIVE=RNAscope.zip pytest tests/rnascope -m upstream   # also rebuilds the snapshot
```

<a id="licensing"></a>

## Licenses

| Item | Terms |
|---|---|
| RNA-Scope datasets | CC BY-NC-SA 4.0, as stated on the [RNA-Scope dataset page](https://www.kaggle.com/datasets/b0aeeed2f6b3dfd43c1ab33b58467a466308d056b6868d861ad00e1074ce384d). |
| RNA-Scope source | Not included: each user fetches it. `patches/rnascope/` holds only short context excerpts. |
| Code bundled in the archive (ESM, RNA-FM, RiNALMo, DNABERT-2, HyenaDNA, Nucleotide Transformer, SpliceBERT, 3UTRBERT, RNABERT) | Their original projects' terms. A run imports RNA-Scope's dataset, head and trainer modules, which load some bundled tokenizers; no bundled weights are used. |
| Model weights | Not included; model-card terms apply. |
| This harness | Repository license. |

Cite RNA-Scope when you report these results: H. Wang, W. Lin, H. Xiao, Q. Ye, Y. Zhang. RNA-Scope:
benchmarking RNA language models for RNA sequence understanding. *NeurIPS 2025 AI for Science Workshop*, 2025.
<https://openreview.net/forum?id=lnV3NXpDiC>
