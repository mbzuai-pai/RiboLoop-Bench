"""What an adapter is built from: a model spec, and the zero-shot scoring modes a family can serve."""

from __future__ import annotations

from dataclasses import dataclass

MASKED_MARGINALS = "masked_marginals"
MASKED_MARGINALS_VARIANT = "masked_marginals_variant"
WT_MARGINALS = "wt_marginals"
AUTOREGRESSIVE = "autoregressive_mean_loglik"
SCORING_MODES = (MASKED_MARGINALS, MASKED_MARGINALS_VARIANT, WT_MARGINALS, AUTOREGRESSIVE)


@dataclass(frozen=True)
class ModelSpec:
    """One benchmarked model variant.

    Attributes:
        alias: Stable label used in tables, unit ids, and score column names.
        family: Adapter family in :data:`riboloop_bench.models.FAMILIES`.
        scoring_mode: One of :data:`SCORING_MODES`.
        nucleotide_limit: Native input budget in nucleotides, excluding boundary tokens.
            Windowing uses this value, so it must be the model's real learned capacity and
            not an aspiration.
        source: Public identity of the weights, for example a Hugging Face repository.
        revision: Immutable revision of ``source``.
        path_env: Environment variable naming the local snapshot directory. The path
            itself stays private.
        parameters: Physical parameter count, or ``None`` when not published.
        alphabet: ``rna`` or ``dna``; a DNA model receives ``U`` folded to ``T``.
        dtype: Requested inference dtype.
        batch_size: Variants per forward pass.
        inference_k: Loop count for K-elastic RiboLoop models, else ``None``.
        add_boundary_tokens: Wrap every input as ``[CLS] … [SEP]``, for a model whose released tokenizer leaves
            the boundary tokens to the caller.
        status: ``enabled`` runs in a formal campaign; ``preflight_required`` must pass a
            recorded runtime check first; ``unavailable`` is declared but not runnable.
        notes: Human-readable constraint or provenance note.
    """

    alias: str
    family: str
    scoring_mode: str
    nucleotide_limit: int
    source: str
    revision: str | None = None
    path_env: str | None = None
    parameters: int | None = None
    alphabet: str = "rna"
    dtype: str = "float32"
    batch_size: int = 64
    inference_k: int | None = None
    add_boundary_tokens: bool = False
    status: str = "enabled"
    notes: str = ""

    @property
    def score_column(self) -> str:
        """Score column name written into prediction and combined files."""
        return f"{self.alias}_score"
