# vendor/

| Path | How it gets here | License |
|---|---|---|
| `RNAGym/` | git submodule, pinned `2828cf9` (`make submodules`) | MIT |
| `RIBOSPAN-FM/` | git submodule, pinned `898821f` | code Apache-2.0; weights non-commercial |
| `rnascope-upstream/` | `make rnascope-fetch RNASCOPE_ARCHIVE=RNAscope.zip` (git-ignored) | none: not redistributed |
| `rna-llm-folding/` | `make folding-fetch` (git-ignored) | none: not redistributed |

Code finds this directory relative to the repository root; `RIBOLOOP_BENCH_VENDOR` overrides it
(`RIBOLOOP_RNASCOPE_UPSTREAM` and `RIBOLOOP_FOLDING_UPSTREAM` override the two fetched checkouts).
