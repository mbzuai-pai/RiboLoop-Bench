# RNA-Scope source corrections

These patches record every change our harness makes to the released RNA-Scope source. They apply,
in order, to the official source archive (`RNAscope.zip`, SHA-256
`0b4896fb6dc7219f8387e372cb4449efde8ab7ac01b4215bd600ad2cc6ebc8c2`) extracted at its root.

| Patch | Files | Change |
| --- | --- | --- |
| `0001-ncrna-category-validation-split.patch` | 1 | ncRNA category trainer requested split `vali`; the released data names it `validation`. |
| `0002-maximize-validation-objectives.patch` | 10 | Ten trainers initialised their best validation score to negative infinity but kept a new best only when `score < best`; they now maximise the declared accuracy, F1, R2, or subset accuracy. |
| `0003-mrna-subcellular-multilabel-predictions.patch` | 1 | mRNA subcellular localisation applied a multiclass `argmax` to its multilabel test predictions; the prediction matrix is now kept. |
| `0004-resumable-best-latest-checkpoints.patch` | 15 | Every trainer imports `riboloop_bench.rnascope.checkpointing.TrainingCheckpoint`, resumes from the latest completed epoch, logs an explicit `epoch:` marker, and after each fully trained, validated, and tested epoch saves `best.pt` (validation objective) and `latest.pt` (head, AdamW, scaler, RNG, early stopping). The 400-epoch cap and the strict `early_stopping > 10` stop rule are unchanged. |

`0004` appends its end-of-epoch block after each trainer's final line, so every patched trainer ends with a newline.

## How the corrected source is built

`scripts/rnascope/fetch_upstream.py` is the canonical builder. It applies the same edits as exact,
guarded byte replacements (`PROTOCOL_PATCHES` and `TRAINER_CHECKPOINTS`): each target must occur
exactly once, or the build fails. It then checks every file against
`configs/rnascope/RNASCOPE_SNAPSHOT.json`. The builder makes one more change that has no patch file:
in `language_models/RNABERT/utils/bert.py`, it replaces an inactive, commented `sys.path.append`
line that names a private home directory of the RNA-Scope authors with a neutral comment. This
patch series leaves that comment unchanged. Without it, `bert.py` is the one file that fails
byte-exact verification; executable code is identical either way.

Applying the patches by hand:

```bash
unzip RNAscope.zip -d rnascope-src
for p in patches/rnascope/0*.patch; do patch -p1 --batch -d rnascope-src < "$p"; done
# or, from inside rnascope-src: git apply --unidiff-zero <repo>/patches/rnascope/0*.patch
```

`0001` keeps its historical zero-context form, so `git apply` needs `--unidiff-zero`.

## Process-local changes (no source edits)

`riboloop_bench.rnascope.upstream.bridge` installs these at run time, inside the worker process:

- RiboLoop tokenizer and embedding dispatch (`model_name: RiboLoop`).
- GPU-visibility protection: the released trainers set `CUDA_VISIBLE_DEVICES='0'` themselves.
  The bridge ignores that write and any attempt to clear an existing `WANDB_API_KEY`.
- A memory-equivalent contact-map forward that computes the released MLP, CNN, and ResNet heads
  without materialising the `[batch, length, length, 2 * embedding]` tensor. Parity tests cover
  outputs and parameter gradients.

The RiboLoop adapter also keeps RNA-Scope's requested padded nucleotide width. Chemical-reactivity
labels need this, because their fixed width can be longer than the observed sequence.

## Provenance of these files

The patches were generated from the pristine archive. Each change was applied in order, using the
builder's own replacement tables, and diffed with `diff -u` after each step. `0001` is the
historical patch file, carried over byte for byte. Applying `0001`–`0004` to the pristine archive
reproduces the builder's 15 trainer files byte for byte, which
`tests/rnascope/test_upstream_snapshot.py::test_patch_series_reproduces_corrected_trainers` checks
when `RIBOLOOP_RNASCOPE_ARCHIVE` is set. The patch context lines are short excerpts of the
RNA-Scope source (see `docs/user/benchmarks/rnascope.md`, "Licenses").
