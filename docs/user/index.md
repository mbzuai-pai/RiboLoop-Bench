# RiboLoop-Bench

RiboLoop-Bench measures what an RNA foundation model has learned. Every benchmark runs your frozen model the same
way, so results compare directly. Run `riboloop-bench` to list the benchmarks, and `riboloop-bench <benchmark>
--help` for its commands.

## Install

```bash
git clone --recurse-submodules https://github.com/mbzuai-pai/RiboLoop-Bench.git && cd RiboLoop-Bench
uv sync --extra all && source .venv/bin/activate
```

[uv](https://docs.astral.sh/uv/) builds one locked environment for every benchmark. Commands that embed or score need
a CUDA or ROCm GPU. [Models](models.md#getting-the-weights) says where each model's weights come from and which
baselines need an environment of their own.

## Zero-shot

The model scores RNA sequences with its own predictions; nothing is trained.

- [RNAGym](benchmarks/rnagym.md): does the model predict which mutations hurt an RNA?

## Frozen embeddings

The model stays frozen; its embeddings are compared directly or a small head is trained on them.

- [RNA-Type](benchmarks/rnatype.md): do embeddings group RNAs by type?
- [RNA-Scope](benchmarks/rnascope.md): do embeddings predict function and protein binding?
- [RNA-LLM Folding](benchmarks/folding.md): do embeddings know the secondary structure?
- [Stacked 2D splits](benchmarks/stacked-splits.md): does that hold for unseen RNA families?
- [PhyloBench](benchmarks/phylobench.md): do embeddings reflect how species are related?
- [BindingBench](benchmarks/binding.md): an RNA–ligand binding-site dataset (evaluation planned).

## Guides

- [Datasets](datasets.md): download the benchmark inputs and partitions.

- [Models](models.md): add your model.
- [Adding a benchmark](adding-a-benchmark.md): add a task.
- [Analysis](analysis.md): result tables, figures and checks.
