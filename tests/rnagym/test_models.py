"""Adapter contracts, exercised through fake tokenizers rather than real weights."""

from __future__ import annotations

import pytest

from riboloop_bench.models import build_adapter
from riboloop_bench.models.base import AdapterError
from riboloop_bench.models.masked_lm import MaskedLanguageModelAdapter, fold_alphabet
from riboloop_bench.models.spec import ModelSpec


class FakeTokenizer:
    """A minimal ESM-style tokenizer: one token per nucleotide between two boundaries."""

    mask_token_id = 24
    unk_token_id = 3
    vocab_size = 25

    def __init__(self, *, prepend: list[int] | None = None, append: list[int] | None = None) -> None:
        self.prepend = [0] if prepend is None else prepend
        self.append = [2] if append is None else append
        self.table = {"A": 4, "C": 5, "G": 6, "U": 7, "T": 7, "-": 19, "N": 18}

    def __call__(self, text, add_special_tokens=True, **kwargs):  # noqa: ANN001, ANN204
        sequences = [text] if isinstance(text, str) else list(text)
        rows = []
        for sequence in sequences:
            body = [self.table.get(character, self.unk_token_id) for character in sequence]
            rows.append(
                ([*self.prepend] if add_special_tokens else []) + body + ([*self.append] if add_special_tokens else [])
            )
        payload = {"input_ids": rows[0] if isinstance(text, str) else rows}
        return payload

    def convert_tokens_to_ids(self, token: str) -> int:
        """Return the vocabulary id of one token."""
        return self.table.get(token, self.unk_token_id)


def _spec(alphabet: str = "rna") -> ModelSpec:
    return ModelSpec(
        alias="Fake",
        family="masked_lm",
        scoring_mode="masked_marginals",
        nucleotide_limit=1022,
        source="fake/fake",
        alphabet=alphabet,
    )


def test_prefix_is_the_leading_offset_not_the_special_token_count() -> None:
    """A tokenizer that both prepends and appends still shifts nucleotides by one."""
    adapter = MaskedLanguageModelAdapter(_spec(), model=None, tokenizer=FakeTokenizer(), device="cpu")
    assert adapter._prefix_length == 1


def test_prefix_handles_multiple_leading_boundaries() -> None:
    """Two prepended boundary tokens give an offset of two."""
    tokenizer = FakeTokenizer(prepend=[0, 0], append=[2])
    adapter = MaskedLanguageModelAdapter(_spec(), model=None, tokenizer=tokenizer, device="cpu")
    assert adapter._prefix_length == 2


def test_missing_mask_token_is_rejected() -> None:
    """A tokenizer without a mask token cannot do masked marginals."""
    tokenizer = FakeTokenizer()
    tokenizer.mask_token_id = None  # type: ignore[assignment]
    with pytest.raises(AdapterError, match="no mask token"):
        MaskedLanguageModelAdapter(_spec(), model=None, tokenizer=tokenizer, device="cpu")


def test_dna_models_fold_uracil_for_lookup() -> None:
    """A DNA-alphabet model resolves U through T, so it never reads the unknown token."""
    adapter = MaskedLanguageModelAdapter(_spec("dna"), model=None, tokenizer=FakeTokenizer(), device="cpu")
    assert adapter._base_id("U") == adapter._base_id("T") == 7
    assert adapter._base_id("U") != FakeTokenizer.unk_token_id


def test_fold_alphabet_is_directional() -> None:
    """Folding maps into the model's own alphabet in both directions."""
    assert fold_alphabet("ACGU", "dna") == "ACGT"
    assert fold_alphabet("ACGT", "rna") == "ACGU"


def test_unknown_family_fails_before_any_download() -> None:
    """A registry entry naming an unimplemented family fails at build time."""
    spec = ModelSpec(
        alias="Mystery",
        family="not_a_family",
        scoring_mode="masked_marginals",
        nucleotide_limit=1022,
        source="x/y",
    )
    with pytest.raises(AdapterError, match="unknown adapter family"):
        build_adapter(spec)


def test_family_scoring_mode_mismatch_is_rejected() -> None:
    """A causal family cannot be declared as a masked scorer."""
    spec = ModelSpec(
        alias="Mismatch",
        family="evo2",
        scoring_mode="masked_marginals",
        nucleotide_limit=8192,
        source="x/y",
    )
    with pytest.raises(AdapterError, match="serves"):
        build_adapter(spec)
