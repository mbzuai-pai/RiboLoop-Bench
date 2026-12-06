# Third-party notices

riboloop-bench is released under the PolyForm Noncommercial License 1.0.0 (see `LICENSE`). It runs, but does not redistribute, several third-party
codebases, models and datasets. This file records what is used, how it reaches your machine, and under which
terms. See the [benchmark guides](docs/user/index.md) for setup and usage.

## Git submodules (`vendor/`, pinned)

| Component | Pin | Used by | License |
|---|---|---|---|
| [RNAGym](https://github.com/MarksLab-DasLab/RNAGym) | `2828cf99316d75daaa8d832a2573cbb25bbd35fe` | rnagym: reference sheet at runtime; `fitness/performance_fitness.py` in parity tests. Metric formulas are re-implemented, not copied. | MIT |
| [RIBOSPAN-FM](https://github.com/GAIR-NLP/RIBOSPAN-FM) | `898821f6594e7385d5064a676233ac8a0e1b9edf` | rnagym, rnatype: `ribospan`, `rnabert` (AIDO.RNA) and RiNALMo classes from `ribospan_benchmarks/model_src`; rnatype pair generator and metrics; parity tests | Code Apache-2.0 (the RiNALMo subtree ships its own Apache-2.0 license). Model weights: RIBOSPAN Non-Commercial Model License |

## Fetched at setup, not included here

| Component | How | Notes |
|---|---|---|
| RNA-Scope source archive (`anonymous.4open.science/r/RNAscope`) | `make rnascope-fetch RNASCOPE_ARCHIVE=RNAscope.zip` builds `vendor/rnascope-upstream/` (git-ignored), checksum-verified against `configs/rnascope/RNASCOPE_SNAPSHOT.json`, then applies `patches/rnascope/` | The archive is not committed. It bundles third-party model code (ESM, RNA-FM, RiNALMo, DNABERT-2, HyenaDNA, Nucleotide Transformer, SpliceBERT, 3UTRBERT, RNABERT); see the [RNA-Scope guide](docs/user/benchmarks/rnascope.md#licensing). |
| [sinc-lab/rna-llm-folding](https://github.com/sinc-lab/rna-llm-folding) | `make folding-fetch` clones `278f5e3` into `vendor/rna-llm-folding/` (git-ignored) and applies `patches/rna-llm-folding/` | Its code, data (ArchiveII, bpRNA, PDB-RNA splits), released scores and predictor weights are not committed. |

`configs/folding/stacked_splits_data/splits.csv` lists the sequence IDs of the RNA-LLM Folding tables with partition
labels and Rfam annotations. It holds no sequences or structures.

The patch files in `patches/` contain short context excerpts of the RNA-Scope and RNA-LLM Folding code they
change.

## Tools and data used to build the stacked splits (downloaded by the user, never redistributed)

| Component | How | Terms |
|---|---|---|
| Rfam 15.1 (`Rfam.cm`, `Rfam.clanin`) | EBI FTP | Rfam data is released under CC0 |
| RNA 3D Motif Atlas 4.14 (HL and IL groups) | BGSU RNA site | CC BY 4.0 |
| bpRNA (`bpRNA.pl`) | Fetched by the user | Cite Danaee et al., *Nucleic Acids Res.* 46:5381 (2018) |
| MMseqs2, Infernal, BLAST+ | Environment modules or conda packages, run as external programs | GPL-3.0 (MMseqs2), BSD-3-Clause (Infernal), public domain (BLAST+) |

## Optional dependencies with strong copyleft

| Package | Used by | License |
|---|---|---|
| [multimolecule](https://github.com/DLS5-Omics/multimolecule) (its own environment, `environments/multimolecule`; see `docs/user/models.md`) | rnagym (the RNAErnie port behind its RNAErnie rows) | **AGPL-3.0.** Installed only in that environment, never in the main one or any extra; imported only for a card from the `multimolecule/` Hub namespace; never vendored. |

## Model weights (downloaded by the user at run time)

| Model | Source | Terms |
|---|---|---|
| RiboLoop 10M-Alpha, 100M-Alpha | `mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base` @ `20260705`, `mbzuai-pai-lab/RiboLoop-FM-100M-Alpha-Base` @ `20260708` | CC BY-NC 4.0 |
| RiboLoop 33M-Beta, 160M-Beta | `mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base` @ `v1.0`, `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` @ `f3231e5` | CC BY-NC 4.0 |
| ERNIE-RNA, HydraRNA | authors' Fairseq checkpoints and source (`ERNIERNA_ROOT`, `HYDRARNA_ROOT`) | see each authors' repository |
| RNA-FM | authors' release (`cuhkaih/rnafm`, loaded with the `fm` package) | code MIT |
| RiNALMo | Zenodo release | code Apache-2.0, weights CC BY 4.0 |
| RNAErnie | original Paddle release, or the `multimolecule/rnaernie` port | see the authors' repository; the multimolecule port is AGPL-3.0 |
| AIDO.RNA / GB.RNA (650M, 1.6B, 1.6B-CDS) | `genbio-ai/*` | GenBio AI Community License |
| RIBOSPAN 1K-15 / 1K-40 / 10K-15 | `SII-GAIR-NLP/*` (10K-15 gated) | RIBOSPAN Non-Commercial Model License |
| Evo 2 | `arcinstitute/evo2_*` | Apache-2.0 |
| structRFM | `heqin-zhu/structRFM` (revision `5fca714`) | MIT |
| ModelGenerator (GB.RNA classes) | genbio-ai/ModelGenerator, optional source checkout | GenBio AI Community License (some files Apache-2.0) |

## Datasets (downloaded by the user; not redistributed here)

RNAGym processed assays (`marks.hms.harvard.edu`; RNAGym is MIT); the RIBOSPAN RNA-type corpus and
`rfam_annotations.tsv.gz` (from the RIBOSPAN-FM repository); RNA-Scope datasets (CC BY-NC-SA 4.0); ArchiveII,
bpRNA-1m, bpRNA-new and PDB-RNA for RNA-LLM Folding (fetched with the upstream repository; see
[Folding](docs/user/benchmarks/folding.md#licenses)).
`configs/rnatype/baselines/*.yaml` transcribe published numbers with their citations.
PhyloBench reads NCBI RefSeq mitochondrial genomes and the NCBI Taxonomy and queries the
TimeTree API for divergence times at run time; none of these are redistributed.
BindingBench derives its binding-site labels, ligand SMILES and splits (`configs/binding/rna_ligand/`) from
[HARIBOSS](https://github.com/COSBlab/HARIBOSS-data) structures and the RCSB PDB; cite HARIBOSS and the PDB.

## Attributions

- RNAGym: "RNAGym: Large-scale benchmarks for RNA fitness and structure prediction", bioRxiv
  10.1101/2025.06.16.660049. RNA-Scope: Wang et al. 2025, NeurIPS 2025 AI for Science Workshop
  (openreview.net/forum?id=lnV3NXpDiC). RNA-LLM Folding: Zablocki et al. 2025, Briefings in Bioinformatics 26(2),
  bbaf137. RIBOSPAN: arXiv:2608.22849. HARIBOSS: Panei et al. 2022, Bioinformatics 38(17):4185.
  structRFM: Zhu et al. 2025, bioRxiv 10.1101/2025.08.06.668731.
