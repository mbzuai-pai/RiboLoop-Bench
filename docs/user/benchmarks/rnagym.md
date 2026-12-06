# RNAGym

RNAGym asks whether a model, with no training at all, can tell which mutations of an RNA keep it working. Each
variant gets a score from the model's own probabilities, and the benchmark measures how well those scores rank the
fitness measured in 70 deep mutational scanning assays (26 ribozymes, 3 tRNAs, 2 aptamers, 37 coding and 2 splicing
mRNAs). A high score means the model has learned what a functional sequence looks like.

## Quick start

Score RNA-FM on the 31 non-coding assays (one GPU; RNA-FM's weights are a local file, `RNA-FM_pretrained.pth`, from
the authors' Hub repository; see [Getting the weights](../models.md#getting-the-weights)):

```bash
hf download cuhkaih/rnafm RNA-FM_pretrained.pth --local-dir .   # 1.2 GB
riboloop-bench rnagym prepare --assays-dir data/rnagym/assays --lock data/rnagym/assay-lock.json \
  --archive data/rnagym/fitness_processed_assays.zip
riboloop-bench rnagym score --model RNA-FM --model-path RNA-FM_pretrained.pth --strategy wt-fill \
  --reference-sheet vendor/RNAGym/fitness/reference_sheet_final.csv --assays-dir data/rnagym/assays \
  --output-dir outputs/rnagym/score/RNA-FM
```

`outputs/rnagym/score/RNA-FM/assay_results.csv` has one signed Spearman ρ per assay. This prints the headline number,
the macro |Spearman| ([Metrics](#details)), here under the wt-fill estimator:

```python
import pandas as pd

rows = pd.read_csv("outputs/rnagym/score/RNA-FM/assay_results.csv")
print(rows["spearman"].abs().groupby(rows["rna_type"]).mean().mean())
```

`--strategy` picks the estimator ([Estimators](#details)); the default, mut-fill, is not the one RNAGym's
leaderboard uses, so set it and report it with the score. `--scope all` scores all 70 assays, `--assay ID --limit 32`
makes a quick smoke run (give it its own `--output-dir`), and `--model` takes the card of any masked model, which is
every card but Evo 2's (see [Models](../models.md)).
Use one output directory per model and strategy: a rerun reuses finished assay files only when they hold the same
strategy and the same variants, and stops otherwise.

## Data

The reference sheet ships in the pinned `vendor/RNAGym` submodule (`rnagym audit` checks it; `--upstream DIR` points
the campaign commands at another RNAGym checkout). The variant tables come as one 22 MB archive: `prepare --archive`
downloads it unless a copy with the protocol's checksum is already there, extracts one `<DMS_ID>.csv` per assay into
`--assays-dir` and writes a checksum lock to `--lock`; `prepare --verify` checks a staged copy against that lock.

## Setup

The [main environment](../index.md#install) runs the campaign's models, with the `evo2` extra for Evo 2. The
registry's `RNAErnie` rows use the multimolecule port, which needs an environment of its own; `score --model` also
takes ERNIE-RNA, HydraRNA and the Paddle RNAErnie from the legacy environment. [Models](../models.md#models-that-need-more-setup)
sets up each.

## Running at full scale

A campaign scores many models in one run, with every input locked by checksum. A suite selects models from the
registry `configs/rnagym/models.yaml`: `full.yaml` (one estimator for every masked model), `aligned.yaml` (the
estimators of the published RNAGym rows) and `smoke.yaml` (a quick wiring check; its numbers mean nothing). The
shipped suites include the RiboLoop models ([Getting the weights](../models.md#getting-the-weights)) and Evo 2
(`evo2` extra), so copy a suite and keep the models you can load. Campaign commands take no `--model-path`: they find local weights through each card's
`path_env` variable (see `configs/models.yaml`), for example `export RNAFM_CHECKPOINT=/path/to/RNA-FM_pretrained.pth`;
a Hub card whose variable is unset is downloaded.

```bash
S=configs/rnagym/suites/full.yaml M=outputs/rnagym/manifests/full.jsonl
riboloop-bench rnagym manifest --suite $S --output $M --plan outputs/rnagym/manifests/full-plan.json
riboloop-bench rnagym check-runtime --models RNA-FM RiNALMo      # load each model, score one variant
riboloop-bench rnagym run --suite $S --manifest $M --assays-dir data/rnagym/assays --run-dir outputs/rnagym/full
riboloop-bench rnagym aggregate --suite $S --manifest $M --assays-dir data/rnagym/assays \
  --run-dir outputs/rnagym/full --output-dir outputs/rnagym/full/tables
```

- The manifest records fingerprints of the protocol, the suite and each model's scoring fields (alias, estimator,
  card identity and operating point); after editing any of them, write a new manifest.
- `run` skips assays already scored and carries on past a failing unit. `--index N` runs one unit, `--models
  ALIAS ...` runs some models, and `--require-single-gpu` refuses to start unless exactly one GPU is visible. Run
  `RNAErnie` and `RNAErnie-wt` with `--models` from the multimolecule environment into the same `--run-dir`.
- `check-runtime --models` loads each model and scores one variant: run it before a long campaign.
  `batch-sizes --models ALIAS ... --output FILE` finds fast batch sizes for `run --batch-sizes FILE`; they change
  speed, not scores.
- `aggregate` needs every unit complete; `--allow-partial` makes a labelled partial table instead.

## Outputs

| Path | Contents |
|---|---|
| `score`: `<output-dir>/<DMS_ID>.csv` | the assay table plus `model_score` and `score_strategy` |
| `score`: `<output-dir>/assay_results.csv` | per assay: signed `spearman`, variant counts, `n_windowed` |
| `<run-dir>/predictions/<alias>/<DMS_ID>.csv` | `mutant`, `DMS_score`, `<alias>_score` |
| `<run-dir>/units/<unit_id>/state.json` | unit state, fingerprints, runtime, per-assay counts |
| `aggregate`: `<output-dir>/leaderboard.md`, `results_by_*.csv`, `assay_level_results.csv`, `summary.json` | campaign metrics, coverage |

## Adding your model

For `score`, a card is all you need ([Adding a model](../models.md#adding-a-model)), then `--model My-RNA-LM`
(`--models-file` for your own card file). For a campaign, add an entry to `configs/rnagym/models.yaml` that names the
card (`card: My-RNA-LM`), gives the row its `alias` and `scoring_mode`, and optionally overrides `nucleotide_limit`,
`dtype` or `inference_k`; then list the alias in a suite and update its `resources.expected_units`.

## Details

**Estimators.** A masked model scores a variant as the sum, over its mutated sites, of `log p(mutant) − log p(wild
type)`. What the model sees changes the number, so report the estimator with every result:

| Estimator | The model sees, for each mutated site | Used by | Registry `scoring_mode` |
|---|---|---|---|
| wt-fill | the wild type, only that site masked | `score --strategy wt-fill` (RNAGym's current leaderboard) | `score` only |
| mut-fill | the variant, only that site masked | `score` (default) | `masked_marginals_variant` |
| joint masked marginals | the wild type, all mutated sites masked | `full.yaml` | `masked_marginals` |
| wt-marginals | the unmasked wild type | `aligned.yaml`; published RNA-FM, RNAErnie | `wt_marginals` |
| autoregressive | causal models: mean log-likelihood of the variant | Evo 2 | `autoregressive_mean_loglik` |

Most variants (95.9%) change several sites, so estimators disagree: on the same RNA-FM checkpoint, wt-marginals gives
0.217 and joint masked marginals 0.167.

**Metrics.** The headline number is the macro |Spearman|: each assay's Spearman ρ against `DMS_score`, made absolute,
averaged within each RNA type, then averaged over the types with equal weight. On the 31 non-coding assays that is the
three types Ribozyme, tRNA and Aptamer (the quick-start snippet); on all 70 it is the five types, the `All` column
of `aggregate`'s Spearman by RNA type table (no `All` when a type is missing). `aggregate` treats AUC
(`max(auc, 1 − auc)`) and |MCC| the same way. Taking |ρ| per assay follows RNAGym and counts anti-correlation as
skill; `score` keeps the sign per assay so you can see the direction. This code reproduces the published RNAGym
leaderboard within 0.001 from RNAGym's released predictions, and `tests/rnagym/test_metrics_parity.py` checks it
against the upstream code.

**Inputs.** As in RNAGym, the wild type is `RAW_CONSTRUCT_SEQ` with `T` → `U` and other non-`AUCG` characters →
`N`; a malformed mutant or a wild-type mismatch is left unscored; DNA-alphabet models get `U` → `T`. A construct
longer than the model's context is windowed around the mutated sites (`score`: around each scored site). Non-coding
constructs (at most 425 nt) are always scored whole; 14 coding assays exceed 1,022 nt and 21 exceed 511 nt, so
short-context models see less of them.

**Protocol choices.** RiboLoop's loop count K is fixed per entry, never tuned per task. The RiNALMo row is not
comparable with RNAGym's published RiNALMo row, whose input reads an unknown token at every `U`. Evo 2 is a genomic DNA model, so short
RNA constructs are off its training distribution.

## Tests

```bash
pytest tests/rnagym -m "not gpu and not slow and not upstream"   # CPU, no data or weights
pytest tests/rnagym -m upstream                                  # needs the vendor/RNAGym submodule
pytest tests/rnagym -m gpu                                       # real weights; set the model path variables
```

## Licenses

RNAGym, its assays included, is MIT; cite "RNAGym: Large-scale benchmarks for RNA fitness and structure
prediction", bioRxiv [10.1101/2025.06.16.660049](https://doi.org/10.1101/2025.06.16.660049), and the original
study of each assay you use. No weights are redistributed: RIBOSPAN weights are non-commercial and
`multimolecule` is AGPL-3.0 (optional). See `THIRD_PARTY_NOTICES.md` for every model's terms.
