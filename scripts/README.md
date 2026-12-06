# Scripts

Every benchmark runs through `riboloop-bench <benchmark> <command>` (see the README). One tool stays here because it
must run without the package installed:

- `rnascope/fetch_upstream.py`: builds `vendor/rnascope-upstream` from the RNA-Scope archive using only the
  standard library (`make rnascope-fetch`).
