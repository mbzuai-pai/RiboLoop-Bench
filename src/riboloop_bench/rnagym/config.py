"""Portable protocol, model-registry, and suite configuration.

A campaign is defined by three documents: the locked benchmark protocol, the model
registry, and a suite that selects models and execution granularity. Each is fingerprinted
with SHA-256 and every fingerprint is stamped into the generated manifest, so a unit
produced under one protocol can never be aggregated under another.

Registry entries name model cards (``configs/models.yaml``) and override only their operating
point, so the registry fingerprint is taken over the resolved model specs, limited to the fields
that can change a score (:data:`SCORING_FIELDS`): editing one of those on a card invalidates
manifests exactly as editing the entry does, and editing a card's notes or parameter count does not.

These documents are portable by construction. :func:`~riboloop_bench.common.config.audit_portable` rejects hostnames,
credentials, ports, and absolute runtime paths at any depth, because model snapshots and
server locations belong in the operator's environment (see a card's ``path_env``), not in
this repository.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from riboloop_bench.common.config import (
    ConfigError,
    FileIdentity,
    audit_portable,
    file_identity,
    load_yaml,
    require_hex,
    require_mapping,
    require_positive_int,
    require_sequence,
)
from riboloop_bench.common.paths import resolve_checkout
from riboloop_bench.common.provenance import fingerprint
from riboloop_bench.models.cards import OPERATING_POINT, CardError, card_for
from riboloop_bench.models.spec import SCORING_MODES, ModelSpec
from riboloop_bench.rnagym.metrics import METRICS, RNA_TYPES

CONFIG_REFERENCE_KEYS = frozenset({"protocol", "models"})
"""Keys whose value points at another configuration file rather than at runtime state.

These may be absolute so a suite can be resolved from outside the repository. They are
still audited for private identity; only the absolute-path rule is relaxed.
"""

REGISTRY_KEYS = frozenset({"alias", "card", "scoring_mode", "status", "batch_size", "notes", *OPERATING_POINT})
"""Keys a registry entry may carry: the card it names, its overrides, and RNAGym's own fields."""

SCORING_FIELDS = (
    "alias",
    "family",
    "source",
    "revision",
    "alphabet",
    "add_boundary_tokens",
    *OPERATING_POINT,
    "scoring_mode",
)
"""The model fields that can change a score: card identity, operating point and estimator.

The registry fingerprint covers only these. The others are documentation (``notes``, ``parameters``),
the operator's snapshot location (``path_env``), speed (``batch_size`` only splits the forward passes,
and ``run --batch-sizes`` overrides it) and which suites may select the entry (``status``).
"""

STATUSES = ("enabled", "preflight_required", "unavailable")

SCHEMA_VERSION = 1


def _load_portable(path: Path) -> dict[str, Any]:
    """A versioned, audited configuration document."""
    document = load_yaml(path)
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(f"{path.name} must declare schema_version: {SCHEMA_VERSION}")
    audit_portable(document, references=CONFIG_REFERENCE_KEYS)
    return document


@dataclass(frozen=True)
class Protocol:
    """The locked RNAGym zero-shot fitness protocol."""

    document: Mapping[str, Any]
    upstream_repository: str
    upstream_commit: str
    submodule_path: str
    reference_sheet: FileIdentity
    expected_assays: int
    rna_types: tuple[str, ...]
    metrics: tuple[str, ...]
    data: Mapping[str, FileIdentity]
    processed_assays: FileIdentity | None = None
    """The archive of variant tables that ``prepare`` downloads (``distribution.processed_assays``)."""

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the canonical protocol document."""
        return fingerprint(self.document)

    def checkout(self, upstream: str | Path | None = None) -> Path:
        """The RNAGym checkout: ``upstream`` when given, else the submodule (see :func:`resolve_checkout`)."""
        return Path(upstream) if upstream is not None else resolve_checkout(self.submodule_path)

    def reference_sheet_path(self, upstream: str | Path | None = None) -> Path:
        """The reference sheet inside the RNAGym checkout."""
        return self.checkout(upstream) / self.reference_sheet.relative_path


@dataclass(frozen=True)
class ModelRegistry:
    """The declared model matrix, resolved against the model cards."""

    models: tuple[ModelSpec, ...]

    @property
    def fingerprint(self) -> str:
        """SHA-256 of each model's :data:`SCORING_FIELDS`."""
        return fingerprint([{name: getattr(model, name) for name in SCORING_FIELDS} for model in self.models])

    def get(self, alias: str) -> ModelSpec:
        """Return one model spec by alias."""
        for model in self.models:
            if model.alias == alias:
                return model
        raise ConfigError(f"unknown model alias: {alias}")

    def enabled(self) -> tuple[ModelSpec, ...]:
        """Return the models whose status permits formal execution."""
        return tuple(model for model in self.models if model.status == "enabled")


@dataclass(frozen=True)
class Suite:
    """One executable selection over the model matrix."""

    document: Mapping[str, Any]
    name: str
    protocol: Protocol
    registry: ModelRegistry
    model_aliases: tuple[str, ...]
    shards_per_model: int
    assay_limit: int | None
    variant_limit: int | None
    expected_units: int

    @property
    def fingerprint(self) -> str:
        """SHA-256 binding the suite to its protocol and registry."""
        return fingerprint(
            {
                "suite": self.document,
                "protocol_sha256": self.protocol.fingerprint,
                "models_sha256": self.registry.fingerprint,
            }
        )

    def models(self) -> tuple[ModelSpec, ...]:
        """Return the selected model specs in suite order."""
        return tuple(self.registry.get(alias) for alias in self.model_aliases)


def load_protocol(path: str | Path) -> Protocol:
    """Load and validate the locked benchmark protocol.

    Raises:
        ConfigError: On a schema violation, an unexpected metric or RNA-type list, a
            malformed checksum, or private runtime identity in the document.
    """
    document = _load_portable(Path(path))
    upstream = require_mapping(document.get("upstream"), "upstream")
    benchmark = require_mapping(document.get("benchmark"), "benchmark")
    data = require_mapping(document.get("data"), "data")

    rna_types = tuple(str(value) for value in require_sequence(benchmark.get("rna_types"), "benchmark.rna_types"))
    if rna_types != RNA_TYPES:
        raise ConfigError(f"benchmark.rna_types must be the upstream five-type list {list(RNA_TYPES)}")
    metrics = tuple(str(value) for value in require_sequence(benchmark.get("metrics"), "benchmark.metrics"))
    if metrics != METRICS:
        raise ConfigError(f"benchmark.metrics must be {list(METRICS)}")

    identities = {name: file_identity(value, f"data.{name}") for name, value in data.items()}
    if "reference_sheet" not in identities:
        raise ConfigError("data.reference_sheet is required")
    archive = require_mapping(document.get("distribution", {}), "distribution").get("processed_assays")

    return Protocol(
        document=document,
        upstream_repository=str(upstream["repository"]),
        upstream_commit=require_hex(upstream.get("commit"), "upstream.commit", 40),
        submodule_path=str(upstream.get("submodule_path", "vendor/RNAGym")),
        reference_sheet=identities["reference_sheet"],
        expected_assays=require_positive_int(benchmark.get("expected_assays"), "benchmark.expected_assays"),
        rna_types=rna_types,
        metrics=metrics,
        data=identities,
        processed_assays=None if archive is None else file_identity(archive, "distribution.processed_assays"),
    )


def _model(entry: Mapping[str, Any], alias: str, cards: str | Path | None) -> ModelSpec:
    """One registry entry resolved against its card."""
    unknown = sorted(set(entry) - REGISTRY_KEYS)
    if unknown:
        raise ConfigError(f"{alias}: unknown keys {unknown}; model fields belong on its card")
    scoring_mode = str(entry.get("scoring_mode", ""))
    if scoring_mode not in SCORING_MODES:
        raise ConfigError(f"{alias}: scoring_mode must be one of {list(SCORING_MODES)}")
    status = str(entry.get("status", "enabled"))
    if status not in STATUSES:
        raise ConfigError(f"{alias}: unknown status {status!r}")
    try:
        card = card_for(entry, cards)
    except CardError as error:
        raise ConfigError(f"{alias}: {error}") from error
    require_positive_int(card.nucleotide_limit, f"{alias}.nucleotide_limit")
    if card.inference_k is not None:
        require_positive_int(card.inference_k, f"{alias}.inference_k")
    return replace(
        card.spec(scoring_mode),
        alias=alias,
        batch_size=require_positive_int(entry.get("batch_size", 64), f"{alias}.batch_size"),
        status=status,
        notes=str(entry.get("notes", "")),
    )


def load_models(path: str | Path, cards: str | Path | None = None) -> ModelRegistry:
    """Load the model registry and resolve every entry against its card.

    Args:
        path: The registry, for example ``configs/rnagym/models.yaml``.
        cards: Card file; the default is ``$RIBOLOOP_BENCH_MODELS`` or ``configs/models.yaml``.

    Raises:
        ConfigError: On a duplicate alias, an unknown card, key, scoring mode or status, a
            non-positive nucleotide limit, or private runtime identity.
    """
    document = _load_portable(Path(path))
    entries = require_sequence(document.get("models"), "models")
    if not entries:
        raise ConfigError("models must declare at least one model")
    models: list[ModelSpec] = []
    for index, entry in enumerate(entries):
        mapping = require_mapping(entry, f"models[{index}]")
        alias = str(mapping.get("alias", "")).strip()
        if not alias:
            raise ConfigError(f"models[{index}].alias is required")
        if any(model.alias == alias for model in models):
            raise ConfigError(f"duplicate model alias: {alias}")
        models.append(_model(mapping, alias, cards))
    return ModelRegistry(models=tuple(models))


def load_suite(path: str | Path) -> Suite:
    """Load a suite together with the protocol and registry it references.

    Relative ``protocol`` and ``models`` paths resolve against the suite file's directory.

    Raises:
        ConfigError: When the declared unit count disagrees with the recomputed matrix, a
            selected alias is unknown, or a selected model is not runnable.
    """
    location = Path(path)
    document = _load_portable(location)
    protocol = load_protocol((location.parent / str(document["protocol"])).resolve())
    registry = load_models((location.parent / str(document["models"])).resolve())

    name = str(document.get("suite", location.stem))
    aliases = tuple(str(value) for value in require_sequence(document.get("model_aliases"), "model_aliases"))
    if not aliases:
        raise ConfigError("model_aliases must select at least one model")
    if len(set(aliases)) != len(aliases):
        raise ConfigError("model_aliases contains duplicates")
    for alias in aliases:
        if registry.get(alias).status == "unavailable":
            raise ConfigError(f"{alias} is declared unavailable and cannot be selected by a suite")

    shards_per_model = require_positive_int(document.get("shards_per_model", 1), "shards_per_model")
    assay_limit = document.get("assay_limit")
    if assay_limit is not None:
        assay_limit = require_positive_int(assay_limit, "assay_limit")
    variant_limit = document.get("variant_limit")
    if variant_limit is not None:
        variant_limit = require_positive_int(variant_limit, "variant_limit")

    assays = assay_limit or protocol.expected_assays
    if shards_per_model > assays:
        raise ConfigError(f"shards_per_model ({shards_per_model}) exceeds the {assays} available assays")

    computed = len(aliases) * shards_per_model
    declared = require_positive_int(
        require_mapping(document.get("resources"), "resources").get("expected_units"),
        "resources.expected_units",
    )
    if declared != computed:
        raise ConfigError(f"resources.expected_units is {declared} but the matrix generates {computed}")

    return Suite(
        document=document,
        name=name,
        protocol=protocol,
        registry=registry,
        model_aliases=aliases,
        shards_per_model=shards_per_model,
        assay_limit=assay_limit,
        variant_limit=variant_limit,
        expected_units=computed,
    )
