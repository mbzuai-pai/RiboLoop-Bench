"""Cross-benchmark analysis: tables and independent checks built on benchmark outputs.

Commands are in :mod:`~riboloop_bench.analysis.cli` (``riboloop-bench analysis``).

``folding_table``
    Cross-model RNA-LLM Folding table builder (pandas).
``folding_verify``
    Independent recomputation of strict base-pair F1 and the embedding gate before the Folding heads.
"""

from __future__ import annotations
