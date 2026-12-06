# Benchmark datasets

These packages provide the inputs and partitions used by RiboLoop-Bench. Preserve the supplied split labels
and use the corresponding benchmark guide for preprocessing and metrics. Downstream head training belongs
to the benchmark protocol; the foundation model stays frozen.

| Benchmark | Hugging Face dataset | Contents |
|---|---|---|
| RNA-Type | [RNA-Type](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNA-Type/tree/main) | 90,000 RNA sequences and five label spaces |
| RNAGym | [RNAGym-Fitness](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNAGym-Fitness/tree/main) | 70 assays and the 31-assay ncRNA selection |
| RNA-LLM Folding | [RNA-LLM-Folding](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNA-LLM-Folding/tree/main) | ArchiveII, bpRNA and PDB-RNA, with source partitions |
| RNA-Scope | [RNA-Scope](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNA-Scope/tree/main) | 41 JSON task files and three LMDB databases |
| Stacked 2D | [Stacked-2D](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-Stacked-2D) | 22,887 partition assignments; join to the Folding data |
| PhyloBench | [PhyloBench](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-PhyloBench) | 4,998 species, 94,962 mitochondrial RNAs and fixed topology quartets |
| BindingBench | [BindingBench](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-FM-Benchmark-BindingBench) | 435 RNA–ligand pairs and three splits |

## Download

```bash
hf auth login
hf download mbzuai-pai-lab/RiboLoop-FM-Benchmark-RNAGym-Fitness \
  --type dataset --revision main --local-dir data/rnagym
```

The resulting directory contains `reference_sheet_final.csv` and `assays/`, accepted by the RNAGym scoring
commands. For RNA-Scope and Folding, the source task tables are under `data/` inside the downloaded folder.
Dataset cards describe each table and include Python loading examples. The three smaller packages also
provide their protocol or link to it. Stacked and Binding CSVs are included in this code repository too.

PhyloBench's frozen sequence and taxonomy inputs reproduce its topology panel. Its TimeTree age tables are
not redistributed; the [PhyloBench guide](benchmarks/phylobench.md) describes retrieving them for research
use. Newly retrieved ages can differ from those used for the paper.

## Sources

Each card names its sources, and its licence where the source gives one. The code's license does not
relicense third-party data. Cite the source benchmark and the underlying datasets for the tasks you use.
