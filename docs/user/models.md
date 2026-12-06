# Models

Every benchmark gets its models from one file, `configs/models.yaml`. Each entry, a **model card**, says how to
load a model and how to feed it. A command that runs one model picks its card with `--model <alias>`; campaign
registries name cards with `card: <alias>`.

```bash
riboloop-bench models list                                   # one row per card
riboloop-bench models check --model RNA-FM --model-path /path/to/RNA-FM_pretrained.pth
```

`check` loads the model and embeds a short test RNA: run it before a long job.

## A model card

```yaml
models:
  - alias: My-RNA-LM          # the name used in outputs and tables
    family: masked_lm         # how to load it (see Adding a model)
    source: my-org/my-rna-lm  # Hugging Face repository, local folder, or checkpoint file name
    nucleotide_limit: 1022    # longest RNA the benchmarks give it (without boundary tokens)
    alphabet: rna             # or dna for a model trained with T instead of U
```

Optional fields: `revision` (Hub revision), `path_env` (an environment variable that points at local weights),
`dtype` (load precision, default float32), `inference_k` (loop count of RiboLoop models), `add_boundary_tokens`
(for a tokenizer released without its `[CLS]`/`[SEP]` template, such as structRFM's), `parameters`, `notes`.

Benchmarks crop or window RNAs longer than `nucleotide_limit`, as each guide says.

Weights are looked up in this order: `--model-path`, the folder or file named by `path_env`, then `source`. For most
cards `source` is a Hugging Face repository, downloaded on first use. For the cards whose weights are local files
(RNA-FM, ERNIE-RNA, RiNALMo, HydraRNA and the Paddle RNAErnie) it is only a name, so pass the file or folder with
`--model-path` or `path_env` ([Getting the weights](#getting-the-weights)). To keep your cards separate, put them
in your own file and pass `--models-file my_models.yaml`.

## Adding a model

**A Hugging Face masked language model** needs only a card with `family: masked_lm`, as above, as long as its
tokenizer turns each nucleotide into exactly one token and it has a mask token. The loader checks this and tells
you what is wrong if not. Models load with `trust_remote_code=True`, so use repositories you trust.

**Any other model** needs a small adapter class in `src/riboloop_bench/models/`, registered in
`riboloop_bench.models.registry.FAMILIES`, which already holds `masked_lm`, `rnafm_native`, `rinalmo`, `rnabert`
(GB.RNA, AIDO.RNA), `ribospan`, `ernierna`, `hydrarna`, `rnaernie_native`, `evo2` and `causal_lm`. It must provide:

- `nucleotide_states(sequences)`: one `[length, hidden]` tensor per RNA, the final-layer state of each nucleotide.
  This is all the frozen-embedding benchmarks need.
- for RNAGym zero-shot scoring, the log-probability methods in `riboloop_bench.rnagym.scoring`
  (`masked_site_log_probs_batch` for the variant scorer).

Copy an existing adapter: `masked_lm.py` for Hugging Face models, `rnafm.py` for a model with its own package.
`tests/models/test_models.py` shows the checks a new family should pass.

## Shipped models

| Alias | Kind | Context (nt) |
|---|---|---|
| 10M-Alpha, 100M-Alpha, 33M-Beta, 160M-Beta | RiboLoop | 1,022 |
| RNA-FM, ERNIE-RNA, HydraRNA, RiNALMo, GB.RNA-1.6B, RIBOSPAN-10K-15 | public baselines | 1,022 |
| RNAErnie | public baseline (original Paddle release) | 510 |
| structRFM | public baseline (structure-guided BERT) | 512 |

`models list` prints one row per card, the rest included (other RIBOSPAN and GB.RNA sizes, AIDO.RNA, Evo 2): alias,
family, source, context, alphabet and loop count K. The other fields are only in `configs/models.yaml`.

### Getting the weights

- **RiboLoop cards**: repositories of the `RiboLoop` organisation on the Hugging Face Hub; they download on first
  use.
- **RNA-FM**: `RNA-FM_pretrained.pth` from the authors' Hub repository:
  `hf download cuhkaih/rnafm RNA-FM_pretrained.pth --local-dir weights` (1.2 GB).
- **RiNALMo**: `rinalmo_giga_pretrained.pt` from the authors' [Zenodo record](https://zenodo.org/records/15043668).
- **HydraRNA**: `HydraRNA_model.pt` from the authors' [Zenodo record](https://zenodo.org/records/20481998).
- **ERNIE-RNA**: `ERNIE-RNA_pretrain.pt` from the [authors' repository](https://github.com/Bruce-ywj/ERNIE-RNA).
- **RNAErnie** (Paddle): the checkpoint folder from the [authors' repository](https://github.com/CatIIIIIIII/RNAErnie).
- **Other cards** download from the Hub on first use; RIBOSPAN-10K-15 is gated, so accept its terms on the Hub first.

### Names in result tables

Benchmark registries give some cards their own row names:

- `Riboloop-10M-Base` is 10M-Alpha at K = 12.
- `Riboloop-100M-Base` is 100M-Alpha at K = 12 in RNAGym and RNA-Type, and at the card's K = 8 in Folding (whose
  K = 12 row is `Riboloop-100M-Base-K12`).
- RNAGym's `RNAErnie` rows are the card `RNAErnie-multimolecule`; the card `RNAErnie` is the original Paddle release.
- In RNAGym, a `-wt` suffix marks the same model scored with wild-type marginals.

### RiboLoop models

RiboLoop models are looped transformers: they reuse the same weights several times, and the number of loops
can be set when the model runs. Alpha models loop one shared block K times (K = 12 for 10M-Alpha, 8 for
100M-Alpha). Beta models run a first block (the Prelude), then a group of blocks (the Core) five times, then a last
block (the Coda). `--k` changes the loop count.

## Models that need more setup

The main environment runs every card except these:

- **ERNIE-RNA, HydraRNA and RNAErnie** (the original Paddle release) need an older stack (Fairseq, PaddlePaddle,
  PyTorch 2.3) and have their own environment (Linux, CUDA 11.8 driver). Point it at local checkouts of the authors'
  ERNIE-RNA and HydraRNA code, and let Paddle find cuDNN:

  ```bash
  uv sync --project environments/legacy && source environments/legacy/.venv/bin/activate
  export HYDRARNA_ROOT=/path/to/HydraRNA ERNIERNA_ROOT=/path/to/ERNIE-RNA
  export LD_LIBRARY_PATH=$(ls -d $VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/*/lib | paste -sd:)
  ```

  Run them with the same commands and output folders as the other models.
- **Evo 2** joins the main environment with `uv sync --extra all --extra evo2` plus the flash-attn wheel built for
  your PyTorch (`uv pip install`; flash-attn 2.8 for a CUDA 12 build). It scores RNAGym variants but gives no
  embeddings.
- **RNAErnie-multimolecule**, the AGPL-3.0 port behind RNAGym's RNAErnie rows, needs `transformers` 5, while the
  main environment stays on 4.57.6. Build its environment and run RNAGym in it:

  ```bash
  uv sync --project environments/multimolecule
  uv run --project environments/multimolecule riboloop-bench rnagym run --models RNAErnie RNAErnie-wt ...
  ```

## From Python

```python
from riboloop_bench.models import load_model, nucleotide_states

model = load_model("RNA-FM", path="/path/to/RNA-FM_pretrained.pth")
states = nucleotide_states(model, ["GGAUCCGAAAGGAUCC"])   # one [16, hidden] float32 tensor
```

`load_model(..., untrained=True, seed=0)` keeps the architecture but uses random weights: a useful control for
"is this signal learned?" (Hugging Face `masked_lm` cards only).
