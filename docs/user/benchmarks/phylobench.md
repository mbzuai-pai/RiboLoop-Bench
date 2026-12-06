# PhyloBench

Has a model learned how species are related? PhyloBench embeds the same 19 mitochondrial RNAs (12S rRNA and 18
tRNAs) from about 5,000 vertebrates, then asks whether distances between those embeddings recover the NCBI
taxonomy and grow with divergence time. The model stays frozen; the only choice made from data is how to read
distances from the embeddings, picked on one set of species and scored on another.

## Quick start

```bash
# 1. build the dataset (CPU; see Data for the three NCBI downloads)
riboloop-bench phylobench build-vertmito --data-dir data/vertmito \
  --gbff mitochondrion.1.genomic.gbff.gz --fasta mitochondrion.1.1.genomic.fna.gz --taxdump ncbi-taxdump/
riboloop-bench phylobench date-clock --data-dir data/vertmito                    # dates the test panel (needs network)
riboloop-bench phylobench date-clock --data-dir data/vertmito --panel clock_dev  # draws and dates the dev panel
riboloop-bench phylobench quartets --data-dir data/vertmito
# 2. embed with your model (GPU)
riboloop-bench phylobench extract --model RNA-FM --model-path /path/to/RNA-FM_pretrained.pth \
  --data-dir data/vertmito --run-dir outputs/phylobench
# 3. score (CPU)
riboloop-bench phylobench evaluate --models RNA-FM --data-dir data/vertmito --run-dir outputs/phylobench \
  --output-dir outputs/eval
riboloop-bench phylobench clock --models RNA-FM --data-dir data/vertmito --run-dir outputs/phylobench \
  --output-dir outputs/clock
```

The headline numbers are in `outputs/eval/test_scores.tsv` (tree topology: the row with `readout` = selected,
`family` = all genes, `stratum` = macro) and `outputs/clock/clock_test.tsv` (molecular clock: `clock_rho` for all
genes). A k-mer baseline is scored alongside (`evaluate --skip-kmer` leaves it out).

## What is measured

- **Tree topology** (main score): for sets of four species, does the embedding agree with the NCBI tree on which
  two pairs belong together? 5,000 such quartets are sampled at each of four depths (same family, order, class,
  above class); chance is 1/3.
- **Molecular clock**: on a panel of about 240 species, the Spearman correlation between embedding distance and
  divergence time (from TimeTree), averaged over species.
- **Clade recovery**: the share of NCBI groups that reappear in a tree built from embedding distances.

Scores are given for the 12S rRNA alone and for all 19 genes combined (each gene weighted equally).

## Data

Download the frozen release-237 sequence, taxonomy and quartet tables first:

```bash
hf download mbzuai-pai-lab/RiboLoop-FM-Benchmark-PhyloBench --type dataset --local-dir data/vertmito
```

These files are ready for `extract` and `evaluate`. TimeTree age tables are not included; `date-clock` retrieves
them for the clock analysis. To build a new sequence dataset, `build-vertmito` reads three public NCBI files:
`mitochondrion.1.genomic.gbff.gz` and `mitochondrion.1.1.genomic.fna.gz` from
<https://ftp.ncbi.nlm.nih.gov/refseq/release/mitochondrion/>, and the unpacked taxonomy dump
<https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz>. It keeps vertebrates that have all 19 genes, at most
three species per genus, and splits species into dev and test by NCBI family. The benchmark was designed on RefSeq
release 237; NCBI serves only the latest release, so expect a slightly different species set.

## Running at full scale

Run `extract` once per model (`--model` takes any card; see [Models](../models.md)), then pass all names to
`evaluate` and `clock` (`--workers` sets how many run in parallel, default 6). Useful options:

- `extract --untrained --name <alias>-untrained`: same architecture with random weights, the control for "is this
  learned?" (Hugging Face `masked_lm` cards only);
- `export --evaluations outputs/eval --clock outputs/clock --data-dir data/vertmito --output-dir outputs/figures
  --trees RNA-FM k-mer`: collects the small tables used to draw summary figures; `--trees` names the models whose
  distance matrices it copies, each of which needs its `clock` output.

ERNIE-RNA, HydraRNA and RNAErnie run in the legacy environment
([Models](../models.md#models-that-need-more-setup)). A sequence longer than the model's context is embedded in
equal windows and their states are joined, so for RNAErnie (510 nt) and structRFM (512 nt) the 12S rRNA is read in
two windows.

## How distances are read

Each model's embeddings are pooled (mean, or means over 8 position bins), transformed (raw, centred, z-scored or
whitened) and compared (cosine or Euclidean). The best combination is chosen on dev species, separately for
topology and for the clock, and applied unchanged to test species. k-mer frequencies get the same choices.
`evaluate` writes the choice to `selection.json`.

Keep in mind: NCBI taxonomy is a classification, not a fitted tree; mitochondrial genes follow the maternal line;
and these RNAs are probably in most models' pretraining data, so this is a probe of what embeddings encode, not a
held-out test.

## Outputs

| Command | Files |
|---|---|
| `build-vertmito`, `date-clock`, `quartets` | `species.tsv`, `sequences.tsv.gz`, QC tables, `clock_node_ages*.tsv`, `quartets_{dev,test}.tsv` |
| `extract` | `<run-dir>/embeddings/<name>.npz` (mean and segment embeddings per sequence) |
| `evaluate` | `test_scores.tsv`, `selection.json`, `dev_grid.tsv`, `panel_metrics.tsv` (clade recovery), `panel_<name>.npz` |
| `clock` | `clock_test.tsv`, `clock_dev_grid.tsv`, `clock_<name>.npz` |
| `export` | the tables above that the figures read, plus `quartets_correct.tsv.gz` and `clock_anchors.tsv` |

## Tests

`pytest tests/phylobench` (CPU only). Extraction itself needs a GPU and model weights.

## Licenses

The frozen package contains NCBI RefSeq and NCBI Taxonomy data; cite both. TimeTree ages are fetched at run time
(cite TimeTree 5, Kumar et al., 2022). [TimeTree terms](https://www.timetree.org/downloads) prohibit
redistribution of its ages and transformations, so retrieve those yourself for permitted research use. Model
weights keep their own terms (`THIRD_PARTY_NOTICES.md`).
