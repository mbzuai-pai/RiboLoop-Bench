"""Protocol, registry, and suite validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from riboloop_bench.common.config import ConfigError
from riboloop_bench.rnagym.config import load_models, load_protocol, load_suite
from riboloop_bench.rnagym.metrics import METRICS, RNA_TYPES


def test_protocol_loads_and_locks_the_upstream_pin(configs: Path) -> None:
    """The shipped protocol declares the pinned commit and the upstream taxonomy."""
    protocol = load_protocol(configs / "protocol.yaml")
    assert len(protocol.upstream_commit) == 40
    assert protocol.expected_assays == 70
    assert protocol.rna_types == RNA_TYPES
    assert protocol.metrics == METRICS
    assert protocol.reference_sheet.rows == 70
    assert len(protocol.fingerprint) == 64


def test_registry_declares_every_requested_variant(configs: Path) -> None:
    """The registry covers the twelve requested variants plus the labelled substitute."""
    registry = load_models(configs / "models.yaml")
    aliases = {model.alias for model in registry.models}
    for expected in (
        "evo2_7b",
        "evo2_7b_262k",
        "evo2_7b_base",
        "RNA-FM",
        "RNAErnie",
        "AIDO.RNA-CDS",
        "RiNALMo",
        "RIBOSPAN-1K-15",
        "RIBOSPAN-1K-40",
        "RIBOSPAN-10K-15",
        "Riboloop-10M-Base",
        "Riboloop-100M-Base",
    ):
        assert expected in aliases, expected
    assert "HydraRNA" not in aliases, "HydraRNA has no RNAGym registry entry"


def test_registry_entries_name_cards_and_override_only_the_operating_point(configs: Path, tmp_path: Path) -> None:
    """Model fields belong on the card; an entry may override nucleotide_limit, dtype and inference_k only."""
    entry = {"alias": "Mine", "card": "RNA-FM", "scoring_mode": "wt_marginals", "nucleotide_limit": 511}
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "models": [entry]}), encoding="utf-8")
    model = load_models(path).get("Mine")
    assert (model.family, model.source, model.nucleotide_limit) == ("rnafm_native", "RNA-FM_pretrained.pth", 511)
    assert model.score_column == "Mine_score", "the entry's own alias names the score column"

    for broken, message in (({**entry, "source": "x/y"}, "unknown keys"), ({**entry, "card": "Nope"}, "unknown model")):
        path.write_text(yaml.safe_dump({"schema_version": 1, "models": [broken]}), encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_models(path)


@pytest.mark.parametrize(
    ("card_edit", "entry_edit", "changes"),
    [
        ({"notes": "edited"}, {}, False),
        ({"parameters": 1}, {}, False),
        ({"path_env": "ELSEWHERE"}, {}, False),
        ({}, {"notes": "edited", "batch_size": 1, "status": "preflight_required"}, False),
        ({"inference_k": 4}, {}, True),
        ({"revision": "other"}, {}, True),
        ({}, {"dtype": "bfloat16"}, True),
        ({}, {"scoring_mode": "wt_marginals"}, True),
    ],
)
def test_registry_fingerprint_covers_only_what_changes_a_score(
    configs: Path, tmp_path: Path, card_edit: dict[str, object], entry_edit: dict[str, object], changes: bool
) -> None:
    """Editing documentation, batch size or status keeps manifests valid; a scoring field invalidates them."""
    card = {"alias": "Mine", "family": "masked_lm", "source": "x/y", "nucleotide_limit": 1022, "inference_k": 12}
    entry = {"alias": "Row", "card": "Mine", "scoring_mode": "masked_marginals", "notes": "n"}

    def fingerprint(name: str, card: dict[str, object], entry: dict[str, object]) -> str:
        cards, registry = tmp_path / f"{name}-cards.yaml", tmp_path / f"{name}-models.yaml"
        cards.write_text(yaml.safe_dump({"models": [card]}), encoding="utf-8")
        registry.write_text(yaml.safe_dump({"schema_version": 1, "models": [entry]}), encoding="utf-8")
        return load_models(registry, cards).fingerprint

    before = fingerprint("before", card, entry)
    after = fingerprint("after", {**card, **card_edit}, {**entry, **entry_edit})
    assert (after != before) is changes


def test_ribospan_1k_pair_isolates_the_mask_ratio(configs: Path) -> None:
    """The two selected RIBOSPAN checkpoints differ only in pretraining mask ratio."""
    registry = load_models(configs / "models.yaml")
    fifteen = registry.get("RIBOSPAN-1K-15")
    forty = registry.get("RIBOSPAN-1K-40")
    assert fifteen.nucleotide_limit == forty.nucleotide_limit == 1022
    assert fifteen.parameters == forty.parameters
    assert fifteen.family == forty.family == "ribospan"
    assert fifteen.alphabet == forty.alphabet == "dna", "RIBOSPAN rewrites U to T, so logits are read at T"


def test_every_registry_family_is_implemented(configs: Path) -> None:
    """No registry entry names a family the code cannot build."""
    from riboloop_bench.models import FAMILIES

    registry = load_models(configs / "models.yaml")
    for model in registry.models:
        assert model.family in FAMILIES, model.alias
        assert model.scoring_mode in FAMILIES[model.family][1], model.alias


def test_evo2_variants_are_scored_autoregressively(configs: Path) -> None:
    """A causal model must not be declared as a masked scorer."""
    registry = load_models(configs / "models.yaml")
    for model in registry.models:
        if model.alias.startswith("evo2"):
            assert model.scoring_mode == "autoregressive_mean_loglik", model.alias
            assert model.alphabet == "dna", model.alias


@pytest.mark.parametrize(
    "suite_name",
    [
        "smoke",
        "full",
        "aligned",
    ],
)
def test_shipped_suites_are_consistent(configs: Path, suite_name: str) -> None:
    """Each suite's declared unit count matches its generated matrix."""
    suite = load_suite(configs / "suites" / f"{suite_name}.yaml")
    assert suite.expected_units == len(suite.model_aliases) * suite.shards_per_model
    assert len(suite.fingerprint) == 64
    assert suite.fingerprint != suite.protocol.fingerprint


def test_suite_rejects_a_wrong_unit_count(configs: Path, tmp_path: Path) -> None:
    """A miscounted suite cannot silently generate a different matrix."""
    document = {
        "schema_version": 1,
        "suite": "miscounted",
        "protocol": str((configs / "protocol.yaml").resolve()),
        "models": str((configs / "models.yaml").resolve()),
        "model_aliases": ["RNA-FM", "Riboloop-10M-Base"],
        "shards_per_model": 1,
        "resources": {"expected_units": 5},
    }
    path = tmp_path / "miscounted.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ConfigError, match="expected_units"):
        load_suite(path)


def test_portable_audit_rejects_private_runtime_identity(tmp_path: Path) -> None:
    """Hostnames and absolute runtime paths cannot enter a portable config."""
    base = {
        "schema_version": 1,
        "upstream": {"repository": "https://example.invalid/repo", "commit": "0" * 40},
        "benchmark": {
            "expected_assays": 1,
            "rna_types": list(RNA_TYPES),
            "metrics": list(METRICS),
        },
        "data": {"reference_sheet": {"relative_path": "a.csv", "bytes": 1, "sha256": "a" * 64}},
    }

    hostile = {**base, "runtime": {"hostname": "gpu-node-01"}}
    path = tmp_path / "hostile.yaml"
    path.write_text(yaml.safe_dump(hostile), encoding="utf-8")
    with pytest.raises(ConfigError, match="private runtime field"):
        load_protocol(path)

    pathful = {**base, "runtime": {"snapshot": "/srv/checkpoints/ckpt/model"}}
    path = tmp_path / "pathful.yaml"
    path.write_text(yaml.safe_dump(pathful), encoding="utf-8")
    with pytest.raises(ConfigError, match="absolute runtime path"):
        load_protocol(path)


def test_the_two_protocols_cover_the_same_checkpoints(configs: Path) -> None:
    """Every model measured under one estimator is also measured under the other.

    The point of the aligned suite is to separate a claim about a model from a claim about
    an estimator. That only works if the two suites cover the same checkpoints, so a gap
    here would silently make some comparison unavailable.
    """
    full = load_suite(configs / "suites" / "full.yaml")
    aligned = load_suite(configs / "suites" / "aligned.yaml")

    def checkpoints(suite) -> set[tuple[str, str | None]]:
        return {(model.source, model.revision) for model in suite.models()}

    assert checkpoints(full) == checkpoints(aligned), "the two protocols must measure the same weights"
    assert len(full.model_aliases) == len(aligned.model_aliases)


def test_aligned_suite_uses_the_published_estimators(configs: Path) -> None:
    """Masked encoders switch to wt-marginals; the causal models are already aligned."""
    aligned = load_suite(configs / "suites" / "aligned.yaml")
    for model in aligned.models():
        expected = "autoregressive_mean_loglik" if model.family == "evo2" else "wt_marginals"
        assert model.scoring_mode == expected, f"{model.alias} declares {model.scoring_mode}"


def test_full_suite_uses_the_masked_estimator(configs: Path) -> None:
    """The primary suite keeps joint masked marginals for every bidirectional encoder."""
    full = load_suite(configs / "suites" / "full.yaml")
    for model in full.models():
        expected = "autoregressive_mean_loglik" if model.family == "evo2" else "masked_marginals"
        assert model.scoring_mode == expected, f"{model.alias} declares {model.scoring_mode}"


def test_score_column_naming_matches_the_protocol(configs: Path) -> None:
    """Score columns follow the upstream '<alias>_score' convention."""
    registry = load_models(configs / "models.yaml")
    assert registry.get("RNA-FM").score_column == "RNA-FM_score"
    assert registry.get("Riboloop-100M-Base").score_column == "Riboloop-100M-Base_score"
