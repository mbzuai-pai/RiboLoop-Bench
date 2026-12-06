"""The locked protocol and the suites that run it: validated, path-neutral and fingerprinted."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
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
)
from riboloop_bench.common.paths import repository_root, resolve_checkout
from riboloop_bench.common.provenance import fingerprint
from riboloop_bench.models.cards import OPERATING_POINT, CardError, ModelCard, card_for

CONFIGS = repository_root() / "configs" / "rnatype"
DEFAULT_PROTOCOL = CONFIGS / "protocol.yaml"


MODEL_KEYS = frozenset({"card", "alias", "hidden_size", *OPERATING_POINT})


@dataclass(frozen=True)
class ModelProtocol:
    """One protocol model: a card at the protocol's operating point.

    Attributes:
        alias: Name in every output (unit IDs, shard and metric files, tables).
        card: The card with the entry's operating-point overrides applied.
        hidden_size: Expected embedding width, checked against every encoded batch.
    """

    alias: str
    card: ModelCard
    hidden_size: int

    @property
    def revision(self) -> str:
        return self.card.revision or self.card.source

    @property
    def path_env(self) -> str:
        return self.card.path_env or ""

    @property
    def k(self) -> int:
        """Loop count passed to every forward; 0 for a model without loops."""
        return self.card.inference_k or 0

    @property
    def nucleotide_limit(self) -> int:
        return self.card.nucleotide_limit

    @property
    def encoded_token_limit(self) -> int:
        """Encoded positions of a full-length input (two boundary tokens): a suite's smallest batch token budget."""
        return self.nucleotide_limit + 2


@dataclass(frozen=True)
class Protocol:
    """Validated scientific protocol."""

    path: Path
    upstream_commit: str
    upstream_submodule_path: str
    data: Mapping[str, FileIdentity]
    models: tuple[ModelProtocol, ...]
    rna_type: Mapping[str, Any]
    long_context: Mapping[str, Any]
    document: Mapping[str, Any]
    upstream: Path | None = None
    """The checkout ``--upstream`` names; ``None`` means the submodule."""

    def model(self, alias: str) -> ModelProtocol:
        """Return a model by its alias."""
        for model in self.models:
            if model.alias == alias:
                return model
        raise ConfigError(f"unknown model alias: {alias}")

    @property
    def checkout(self) -> Path:
        """``upstream`` when given, else the RIBOSPAN-FM submodule (``RIBOLOOP_BENCH_VENDOR`` moves it)."""
        return self.upstream or resolve_checkout(self.upstream_submodule_path)

    @property
    def fingerprint(self) -> str:
        """Path-neutral SHA-256 over the parsed protocol and the cards its models resolve to."""
        return fingerprint({"protocol": self.document, "cards": [asdict(model.card) for model in self.models]})


@dataclass(frozen=True)
class Suite:
    """Validated portable campaign suite."""

    path: Path
    name: str
    protocol: Protocol
    rna_type_enabled: bool
    rna_type_rows: int
    rna_type_shards_per_model: int
    batch_token_budget: Mapping[str, int]
    max_batch_size: int
    long_context_enabled: bool
    long_context_shards_per_model: int
    long_context_profile: str
    group_size: int
    expected_units: int
    expected_groups: int
    document: Mapping[str, Any]

    @property
    def fingerprint(self) -> str:
        """SHA-256 over the suite and its protocol's fingerprint."""
        return fingerprint({"suite": self.document, "protocol_sha256": self.protocol.fingerprint})


def _model_entry(value: Any, index: int) -> ModelProtocol:
    """``{card, alias?, hidden_size, nucleotide_limit?, dtype?, inference_k?}``."""
    where = f"models[{index}]"
    item = require_mapping(value, where)
    unknown = set(item) - MODEL_KEYS
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    try:
        card = card_for(item)
    except CardError as error:
        raise ConfigError(f"{where}: {error}") from error
    return ModelProtocol(
        alias=str(item.get("alias") or card.alias),
        card=card,
        hidden_size=require_positive_int(item.get("hidden_size"), f"{where}.hidden_size"),
    )


def load_protocol(path: str | Path = DEFAULT_PROTOCOL, *, upstream: str | Path | None = None) -> Protocol:
    """Load and validate the locked benchmark protocol; ``upstream`` replaces the submodule checkout."""
    config_path = Path(path).expanduser().resolve()
    document = load_yaml(config_path)
    audit_portable(document)
    if document.get("schema_version") != 1:
        raise ConfigError("protocol schema_version must be 1")
    upstream_doc = require_mapping(document.get("upstream"), "upstream")
    data_doc = require_mapping(document.get("data"), "data")
    models_doc = document.get("models")
    if not isinstance(models_doc, list) or not models_doc:
        raise ConfigError("models must be a non-empty list")
    models = tuple(_model_entry(value, index) for index, value in enumerate(models_doc))
    if len({model.alias for model in models}) != len(models):
        raise ConfigError("model aliases must be unique")
    return Protocol(
        path=config_path,
        upstream_commit=require_hex(upstream_doc.get("commit"), "upstream.commit", 40),
        upstream_submodule_path=str(upstream_doc.get("submodule_path", "")),
        data={str(name): file_identity(value, f"data.{name}") for name, value in data_doc.items()},
        models=models,
        rna_type=require_mapping(document.get("rna_type"), "rna_type"),
        long_context=require_mapping(document.get("long_context"), "long_context"),
        document=document,
        upstream=Path(upstream).expanduser().resolve() if upstream is not None else None,
    )


def load_suite(path: str | Path, *, upstream: str | Path | None = None) -> Suite:
    """Load a suite and the protocol it names (relative to the suite file); ``upstream`` as for the protocol."""
    suite_path = Path(path).expanduser().resolve()
    document = load_yaml(suite_path)
    audit_portable(document)
    if document.get("schema_version") != 1:
        raise ConfigError("suite schema_version must be 1")
    protocol = load_protocol(suite_path.parent / str(document.get("protocol", "")), upstream=upstream)
    rna = require_mapping(document.get("rna_type"), "rna_type")
    long = require_mapping(document.get("long_context"), "long_context")
    resources = require_mapping(document.get("resources"), "resources")
    budgets_doc = require_mapping(rna.get("batch_token_budget"), "rna_type.batch_token_budget")
    budgets = {
        str(name): require_positive_int(value, f"batch_token_budget.{name}") for name, value in budgets_doc.items()
    }
    missing_budgets = {model.alias for model in protocol.models} - set(budgets)
    if missing_budgets:
        raise ConfigError(f"missing batch token budgets: {sorted(missing_budgets)}")
    small = {m.alias: m.encoded_token_limit for m in protocol.models if budgets[m.alias] < m.encoded_token_limit}
    if small:
        raise ConfigError(f"batch_token_budget below nucleotide_limit + 2 (the minimum, per alias): {small}")
    suite = Suite(
        path=suite_path,
        name=str(document.get("suite", "")),
        protocol=protocol,
        rna_type_enabled=bool(rna.get("enabled", False)),
        rna_type_rows=require_positive_int(rna.get("rows"), "rna_type.rows"),
        rna_type_shards_per_model=require_positive_int(rna.get("shards_per_model"), "rna_type.shards_per_model"),
        batch_token_budget=budgets,
        max_batch_size=require_positive_int(rna.get("max_batch_size"), "rna_type.max_batch_size"),
        long_context_enabled=bool(long.get("enabled", False)),
        long_context_shards_per_model=require_positive_int(
            long.get("shards_per_model"), "long_context.shards_per_model"
        ),
        long_context_profile=str(long.get("profile", "")),
        group_size=require_positive_int(resources.get("group_size"), "resources.group_size"),
        expected_units=require_positive_int(resources.get("expected_units"), "resources.expected_units"),
        expected_groups=require_positive_int(resources.get("expected_groups"), "resources.expected_groups"),
        document=document,
    )
    if not suite.name or not suite.long_context_profile:
        raise ConfigError("suite and long_context.profile must be non-empty")
    if suite.rna_type_rows > int(protocol.data["rna_type_sequences"].rows or 0):
        raise ConfigError("suite requests more RNA-type rows than the protocol dataset")
    actual_units = len(protocol.models) * (
        (suite.rna_type_shards_per_model if suite.rna_type_enabled else 0)
        + (suite.long_context_shards_per_model if suite.long_context_enabled else 0)
    )
    actual_groups = (actual_units + suite.group_size - 1) // suite.group_size
    if actual_units != suite.expected_units or actual_groups != suite.expected_groups:
        raise ConfigError(
            f"suite resource totals disagree: units={actual_units}/{suite.expected_units}, "
            f"groups={actual_groups}/{suite.expected_groups}"
        )
    return suite
