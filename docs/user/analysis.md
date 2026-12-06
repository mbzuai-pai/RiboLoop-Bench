# Result analysis

These tools work on benchmark outputs instead of running a benchmark: they collect RNA-LLM Folding leaderboards into
one table and re-check Folding results independently of the code that produced them. Each is a `riboloop-bench
analysis` command; `riboloop-bench analysis --help` lists them.

## Folding table

```bash
riboloop-bench analysis folding-table --config my_runs.yaml --output-dir tables
```

`folding-table` collects [RNA-LLM Folding](benchmarks/folding.md) leaderboards into one table. `my_runs.yaml` is a
copy of `configs/analysis/folding_table.example.yaml` that lists your summary folders and the models to show; the
command writes `folding_all_models.json` and two Markdown tables into `tables/`. Each row is one model from one run.
The four tracks are per-RNA median F1, and **LOFO** (leave one family out) is the mean of the nine ArchiveII family
medians. The command stops if a test count differs from the release, a value is outside [0, 1], or the paper's rows
differ between runs.

## Checking Folding results

Two commands check a Folding run without the code that scored it. Before the heads are trained,
`check-folding-embeddings` checks that the embeddings hold every released RNA, with shape `(L, hidden)` and finite
float32 values. After the run, `verify-folding` checks the 16 heads, the released train and test RNAs and the 17
prediction files, recomputes the per-RNA scores and leaderboards from the raw predictions, and requires the saved
scores to match to 1e-12 (`--rerun` checks several models with lighter head checks).

Both read one run folder, `R`, with `embeddings/`, `outputs/` and `summary/`. Run the Folding benchmark into it with
`folding campaign --run-dir R/outputs` and `folding summarize --run-dir R/outputs --output-dir R/summary`, then link
the embeddings:

```bash
ln -s "$PWD/vendor/rna-llm-folding/data/embeddings" R/embeddings
riboloop-bench analysis verify-folding --data-dir vendor/rna-llm-folding/data --run-dir R --models <name> \
  --hidden-size <width>
```

**Strict F1** of one RNA compares sets of 1-based base pairs: F1 = 2TP / (|gold| + |predicted|), where TP counts
the shared pairs. Two empty sets score 1. A pair shifted by one position is a miss.
