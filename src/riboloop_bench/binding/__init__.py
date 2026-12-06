"""Binding benchmarks: RNA with its binding partners.

- :mod:`riboloop_bench.binding.rna_ligand`: per-residue small-molecule binding sites, and the split that keeps
  homologous sequences and shared ligands out of different partitions.
- :mod:`riboloop_bench.binding.hariboss`: how those pairs are built from the HARIBOSS tables.
"""

from __future__ import annotations

from riboloop_bench.binding.rna_ligand import PARTITIONS, data_dir, split_pairs

__all__ = ["PARTITIONS", "data_dir", "split_pairs"]
