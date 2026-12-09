<!-- riboloop:header (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/banners/bench.webp" alt="RiboLoop Bench" width="100%"></a>
</p>
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/badges/page.svg" alt="Project page: open" height="24"></a>
  <a href="https://riboloop-demo.hf.space"><img src="https://pa-interp.github.io/riboloop/brand/badges/demo.svg" alt="Demo: try it" height="24"></a>
  <a href="https://arxiv.org/abs/2612.12434"><img src="https://pa-interp.github.io/riboloop/brand/badges/paper.svg" alt="Paper: arXiv" height="24"></a>
  <a href="https://github.com/mbzuai-pai/RiboLoop"><img src="https://pa-interp.github.io/riboloop/brand/badges/code.svg" alt="Code: GitHub" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42"><img src="https://pa-interp.github.io/riboloop/brand/badges/models.svg" alt="Models: Hugging Face" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3"><img src="https://pa-interp.github.io/riboloop/brand/badges/datasets.svg" alt="Datasets: Hugging Face" height="24"></a>
</p>
<!-- /riboloop:header -->

# RiboLoop-Bench

RiboLoop-Bench measures what an RNA foundation model has learned. It runs your model, frozen, on a set of
benchmarks: predicting the effect of mutations, telling RNA types apart, function and binding tasks, secondary
structure, and recovering how species are related. Every benchmark runs the same way for every model, so results
compare directly.

[Benchmarks](#benchmarks) · [Installation](#installation) · [Quick start](#quick-start) · [Your model](#your-model) · [Development](#development) · [License](#license) · [Citation](#citation)

## Benchmarks

| Benchmark | What it asks | How the model is read |
|---|---|---|
| [RNAGym](docs/user/benchmarks/rnagym.md) | Does the model predict which mutations hurt an RNA? | zero-shot: the model's own probabilities, nothing trained |
| [RNA-Type](docs/user/benchmarks/rnatype.md) | Do embeddings group RNAs by type? | nearest neighbours of pooled embeddings, nothing trained |
| [RNA-Scope](docs/user/benchmarks/rnascope.md) | Do embeddings predict function and protein binding? | RNA-Scope's released heads, trained on frozen embeddings |
| [RNA-LLM Folding](docs/user/benchmarks/folding.md) | Do embeddings know the secondary structure? | a 2D convolutional head, trained on frozen embeddings |
| [Stacked 2D splits](docs/user/benchmarks/stacked-splits.md) | Does that hold for RNA families unseen in training? | the Folding head on stricter splits |
| [PhyloBench](docs/user/benchmarks/phylobench.md) | Do embeddings reflect how species are related? | embedding distances against the NCBI taxonomy |
| [BindingBench](docs/user/benchmarks/binding.md) | Which residues of an RNA bind a small molecule? | dataset and splits (evaluation planned) |

The [dataset guide](docs/user/datasets.md) links the seven benchmark data packages and their loading instructions.

The model is never updated. Where a benchmark trains a head, the commands train it too, with the released protocol.

## Installation

One environment runs every benchmark. [uv](https://docs.astral.sh/uv/) builds it from `uv.lock`, so every machine
gets the same versions: Python 3.12, PyTorch 2.7.1, `transformers` 4.57.6 and the rest pinned.

```bash
git clone --recurse-submodules https://github.com/mbzuai-pai/RiboLoop-Bench.git
cd RiboLoop-Bench
uv sync --extra all && source .venv/bin/activate
```

Commands that embed or score need a CUDA or ROCm GPU. On a Mac, `models check`, RNA-Type `evaluate` and the
steps that read saved outputs run on the CPU.

The lock takes PyTorch from PyPI: the CUDA 12.6 build on Linux, the CPU/MPS build on macOS. For another build, replace
it inside the environment and run with `uv run --no-sync` (a plain `uv sync` puts the locked build back):

```bash
uv pip install --reinstall torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118   # or rocm6.3, cpu
```

Without uv, install PyTorch 2.7.1 for your GPU and then `pip install -e ".[all]"`; the other versions are then not
pinned. Reruns on one PyTorch build give identical embeddings and zero-shot scores; another build of the same version
(a different CUDA or ROCm) moves bf16 embeddings by about 0.1–0.6% and log-probabilities by about 10⁻⁶.

Three baselines, ERNIE-RNA, HydraRNA and the original Paddle RNAErnie, need an older stack and have their own locked
environment in `environments/legacy`. Evo 2 joins the main environment through the `evo2` extra; the `multimolecule`
port of RNAErnie needs `transformers` 5 and has `environments/multimolecule`.
[Models](docs/user/models.md#models-that-need-more-setup) sets up each of them.

## Quick start

```bash
riboloop-bench                           # list the benchmarks
riboloop-bench models list               # list the models it knows
riboloop-bench rnagym --help             # list one benchmark's commands
```

For a first score, follow the [RNAGym quick start](docs/user/benchmarks/rnagym.md#quick-start): on one GPU it scores
RNA-FM on the 31 non-coding assays, and a short Python snippet turns the per-assay results into one number, the macro
|Spearman| between its scores and the measured fitness. Every benchmark guide starts with the few commands that take
you from nothing to a score; the [guide index](docs/user/index.md) lists them all.

## Your model

A model is one entry in `configs/models.yaml`. A Hugging Face masked language model with one token per nucleotide
needs nothing else:

```yaml
models:
  - alias: My-RNA-LM
    family: masked_lm
    source: my-org/my-rna-lm      # Hugging Face repository or local folder
    nucleotide_limit: 1022
```

```bash
riboloop-bench models check --model My-RNA-LM          # loads it and embeds a test RNA
riboloop-bench rnagym score --model My-RNA-LM --strategy wt-fill \
  --reference-sheet vendor/RNAGym/fitness/reference_sheet_final.csv --assays-dir data/rnagym/assays \
  --output-dir outputs/rnagym/score/My-RNA-LM            # RNAGym, as in its quick start
```

The commands that embed or score with one model take `--model <alias>`: RNAGym `score`, RNA-Type `evaluate`,
RNA-Scope `cache-pooled` and `cache-tokens`, Folding `extract` (the stacked splits reuse its embeddings) and
PhyloBench `extract`. Multi-model runs (the RNAGym and RNA-Type suites) list their models in a config file, by card
alias. [Models](docs/user/models.md) explains the fields and how to support other kinds of model;
[Adding a benchmark](docs/user/adding-a-benchmark.md) explains how to add a task.

## Development

```bash
make install                   # the locked environment, with the development tools
make lint typecheck test       # the checks CI runs, on CPU
```

After changing dependencies, run `make lock` and commit the lock files.

## License

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE), for non-commercial use; copyright 2026 Jiahao Zhang and Shiyu Jiang.
Third-party code, models and data keep their own terms: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and cite each benchmark's authors as its guide asks.

<!-- riboloop:citation (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Citation

If you use RiboLoop in your work, please cite the paper ([arXiv:2612.12434](https://arxiv.org/abs/2612.12434)):

```bibtex
@misc{zhang2026riboloop,
  title         = {RiboLoop: A parameter-efficient and interpretable RNA foundation Model},
  author        = {Jiahao Zhang and Shiyu Jiang and Xinyue Xu and Jiayuan Ding and Hao Wang and Mohsen Guizani and Fakhreddine Karray and Le Song and Chenglong Li and Adrian Weller and Yanjun Li and Lijie Hu},
  year          = {2026},
  eprint        = {2612.12434},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.BM},
  url           = {https://arxiv.org/abs/2612.12434}
}
```

<!-- /riboloop:citation -->

<!-- riboloop:resources (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Project resources

| Resource | Where |
|---|---|
| Project page | [pa-interp.github.io/riboloop](https://pa-interp.github.io/riboloop/) |
| Demo | [riboloop-demo.hf.space](https://riboloop-demo.hf.space) |
| Paper | [arXiv:2612.12434](https://arxiv.org/abs/2612.12434) |
| Code | [RiboLoop](https://github.com/mbzuai-pai/RiboLoop) (models and inference) · [RiboLoop-Bench](https://github.com/mbzuai-pai/RiboLoop-Bench) (benchmarks) · [RiboLoop-SAE](https://github.com/mbzuai-pai/RiboLoop-SAE) (sparse autoencoders) · [SAEFlow](https://github.com/mbzuai-pai/saeflow) (general SAE training) |
| Models | [Foundation models](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42) · [Sparse autoencoders](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sparse-autoencoders-6b0728d5ab380775445fd420) · [Trained heads](https://huggingface.co/mbzuai-pai-lab/RiboLoop-Heads) |
| Datasets | [Benchmark datasets](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3) · [SAE sequences and concepts](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sae-datasets-6b0728db37477c9c532573ce) |

<!-- /riboloop:resources -->
