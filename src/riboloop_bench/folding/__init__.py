"""RiboLoop additions to the RNA-LLM Folding benchmark (Zablocki et al., 2025); commands: ``riboloop-bench folding``.

The benchmark itself (data, splits, released scores and the 2D ResNet predictor) lives in the
upstream repository ``sinc-lab/rna-llm-folding``, fetched at a pinned commit and patched from
``patches/rna-llm-folding/`` (:mod:`~riboloop_bench.folding.upstream`). This package only holds what RiboLoop added:

- :mod:`~riboloop_bench.folding.config`: constants and the registry of shipped operating points;
- :mod:`~riboloop_bench.folding.adapter_embeddings`: frozen embeddings of any carded model;
- :mod:`~riboloop_bench.folding.embedding_io`: HDF5 embedding validation;
- :mod:`~riboloop_bench.folding.units`: one paper-compatible train/test unit;
- :mod:`~riboloop_bench.folding.campaign`: unit scheduling across independent GPU tasks;
- :mod:`~riboloop_bench.folding.summarize`: strict per-RNA F1 and merged leaderboards;
- :mod:`~riboloop_bench.folding.stacked_splits`: the stacked clan and motif splits of the pooled data
  (``riboloop-bench splits``) and pooled embeddings for the optional ``stacked-<level>`` units.

Importing this package does not import torch, transformers, pandas or h5py.
"""
