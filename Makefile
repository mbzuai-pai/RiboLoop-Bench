# riboloop-bench. One uv environment (uv.lock) runs every benchmark and the tests; ERNIE-RNA, HydraRNA and the Paddle
# RNAErnie use environments/legacy, the multimolecule RNAErnie port environments/multimolecule.
PY ?= python
PYTEST = $(PY) -m pytest
CPU = -m "not slow and not gpu and not upstream"
BENCHMARKS = models rnagym rnatype rnascope folding phylobench binding analysis

.PHONY: help install hooks lint format typecheck test test-gpu smoke docs clean submodules \
	$(addprefix test-,$(BENCHMARKS)) $(addprefix test-upstream-,$(BENCHMARKS)) \
	rnascope-fetch rnascope-verify rnascope-audit folding-fetch folding-check rnagym-audit lock

help:  ## list targets
	@grep -E '^[a-zA-Z0-9_%-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

install:  ## create .venv from uv.lock with every benchmark and the dev tools
	uv sync --extra all

lock:  ## re-resolve uv.lock and the two model environments' locks after a dependency change
	uv lock
	uv lock --project environments/legacy
	uv lock --project environments/multimolecule

submodules:  ## check out vendor/RNAGym and vendor/RIBOSPAN-FM at their pinned commits
	git submodule update --init --recursive

hooks:
	pre-commit install

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

format:
	$(PY) -m ruff check --fix src tests scripts
	$(PY) -m ruff format src tests scripts

typecheck:
	$(PY) -m mypy src

test:  ## CPU unit tests of every benchmark
	$(PYTEST) tests $(CPU)

test-gpu:  ## GPU tests; see each benchmark guide for required model paths
	$(PYTEST) tests -m gpu

smoke:
	$(PYTEST) tests/smoke

$(addprefix test-,$(BENCHMARKS)): test-%:
	$(PYTEST) tests/$* $(CPU)

$(addprefix test-upstream-,$(BENCHMARKS)): test-upstream-%:
	$(PYTEST) tests/$* -m upstream

rnagym-audit:  ## check the RNAGym submodule against the pinned protocol
	$(PY) -m riboloop_bench rnagym audit

rnascope-fetch:  ## build vendor/rnascope-upstream from the RNA-Scope archive: make rnascope-fetch RNASCOPE_ARCHIVE=RNAscope.zip
	$(PY) scripts/rnascope/fetch_upstream.py --archive $(RNASCOPE_ARCHIVE)

rnascope-verify:
	$(PY) scripts/rnascope/fetch_upstream.py --verify

rnascope-audit:
	$(PY) -m riboloop_bench rnascope audit

folding-fetch:  ## clone sinc-lab/rna-llm-folding @278f5e3 into vendor/ and apply patches/rna-llm-folding
	$(PY) -m riboloop_bench folding fetch

folding-check:
	$(PY) -m riboloop_bench folding fetch --verify

docs:
	mkdocs serve -f docs/mkdocs.yml

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage docs/site
