"""RNA-Type: sharded embedding extraction, exact-order merge, scoring of the five paper label spaces, and a one-model
evaluation without shards."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from riboloop_bench.common.download import verify_file
from riboloop_bench.common.io import write_csv, write_json_atomic, write_jsonl
from riboloop_bench.common.sharding import shard_bounds
from riboloop_bench.models.cards import ModelCard
from riboloop_bench.rnatype.config import ModelProtocol, Protocol, Suite
from riboloop_bench.rnatype.data import (
    RfamHit,
    SequenceRecord,
    load_rna_type_records,
    normalize_sequence,
    rfam_mapping,
    write_rfam_mapping,
)
from riboloop_bench.rnatype.metrics import KnnMetrics, evaluate_rna_type_spaces
from riboloop_bench.rnatype.model import AdapterEncoder, NucleotideEncoder, load_encoder, plan_length_batches
from riboloop_bench.rnatype.sharding import merge_embedding_shards, write_embedding_shard, write_npy_atomic
from riboloop_bench.rnatype.tables import BASELINES, write_rna_type_table


def _safe_shard_metadata(suite: Suite, model: ModelProtocol, *, dataset_sha256: str) -> dict[str, Any]:
    return {
        "task": "rna_type",
        "suite": suite.name,
        "suite_sha256": suite.fingerprint,
        "protocol_sha256": suite.protocol.fingerprint,
        "upstream_commit": suite.protocol.upstream_commit,
        "dataset_sha256": dataset_sha256,
        "model_alias": model.alias,
        "model_revision": model.revision,
        "inference_k": model.k,
        "pooling": "mean",
        "storage_dtype": "float32",
    }


def embed_records(
    encoder: NucleotideEncoder,
    records: Sequence[SequenceRecord],
    *,
    token_budget: int,
    max_batch_size: int,
    desc: str,
) -> NDArray[np.float32]:
    """Mean-pooled FP32 embeddings in record order; each sequence keeps its first ``nucleotide_limit`` nucleotides."""
    model = encoder.protocol
    sequences = [normalize_sequence(record.sequence)[: model.nucleotide_limit] for record in records]
    plans = plan_length_batches(sequences, token_budget=token_budget, max_batch_size=max_batch_size)
    embeddings = np.empty((len(sequences), model.hidden_size), dtype=np.float32)
    for plan in tqdm(plans, desc=desc, leave=False):
        batch_vectors = encoder.mean_pool_batch([sequences[index] for index in plan.indices])
        embeddings[np.asarray(plan.indices, dtype=np.int64)] = batch_vectors
    return embeddings


def extract_rna_type_shard(
    suite: Suite,
    *,
    model: ModelProtocol,
    shard_index: int,
    dataset_path: str | Path,
    output_root: str | Path,
    encoder: NucleotideEncoder | None = None,
    device: str | None = None,
) -> Path:
    """Extract one deterministic RNA-Type embedding shard with the entry's encoder."""

    identity = suite.protocol.data["rna_type_sequences"]
    records = load_rna_type_records(dataset_path, expected_rows=int(identity.rows or 0))
    records = records[: suite.rna_type_rows]
    bounds = shard_bounds(len(records), suite.rna_type_shards_per_model, shard_index)
    shard_records = records[bounds.start : bounds.stop]
    owned_encoder = encoder is None
    if encoder is None:
        encoder = load_encoder(model, device=device)
    if encoder.protocol.alias != model.alias:
        raise ValueError("encoder model does not match requested shard model")
    started = time.monotonic()
    try:
        embeddings = embed_records(
            encoder,
            shard_records,
            token_budget=int(suite.batch_token_budget[model.alias]),
            max_batch_size=suite.max_batch_size,
            desc=f"{model.alias} shard {shard_index}",
        )
    finally:
        if owned_encoder:
            encoder.close()
    elapsed = time.monotonic() - started
    directory = Path(output_root) / "embeddings" / model.alias / "shards"
    metadata = {
        **_safe_shard_metadata(suite, model, dataset_sha256=identity.sha256),
        "elapsed_seconds": elapsed,
        "processed_rows": len(shard_records),
        "truncated_rows": sum(record.original_length > model.nucleotide_limit for record in shard_records),
    }
    return write_embedding_shard(
        directory,
        bounds=bounds,
        global_indices=np.arange(bounds.start, bounds.stop, dtype=np.int64),
        embeddings=embeddings,
        metadata=metadata,
    )


def merge_rna_type_model(
    suite: Suite,
    *,
    model: ModelProtocol,
    dataset_path: str | Path,
    output_root: str | Path,
) -> tuple[NDArray[np.float32], list[SequenceRecord]]:
    """Merge one model's shards and emit stable row metadata."""

    identity = suite.protocol.data["rna_type_sequences"]
    records = load_rna_type_records(dataset_path, expected_rows=int(identity.rows or 0))[: suite.rna_type_rows]
    required = _safe_shard_metadata(suite, model, dataset_sha256=identity.sha256)
    directory = Path(output_root) / "embeddings" / model.alias
    embeddings, shard_metadata = merge_embedding_shards(
        directory / "shards",
        shard_count=suite.rna_type_shards_per_model,
        expected_rows=len(records),
        required_metadata=required,
    )
    if embeddings.shape[1] != model.hidden_size:
        raise ValueError(f"merged hidden size mismatch: {embeddings.shape[1]} != {model.hidden_size}")
    write_npy_atomic(directory / "embeddings.npy", embeddings)
    write_jsonl(
        directory / "ids.jsonl",
        (
            {
                "index": record.index,
                "seq_id": record.seq_id,
                "rna_type": record.rna_type,
                "original_length": record.original_length,
                "stored_length": len(record.sequence),
                "model_input_length": min(len(record.sequence), model.nucleotide_limit),
                "truncated_for_model": len(record.sequence) > model.nucleotide_limit,
            }
            for record in records
        ),
    )
    meta = {
        **required,
        "rows": len(records),
        "embedding_dim": int(embeddings.shape[1]),
        "embedding_file": "embeddings.npy",
        "ids_file": "ids.jsonl",
        "shards": shard_metadata,
        "state": "complete",
    }
    write_json_atomic(directory / "meta.json", meta)
    return embeddings, records


def _metrics_rows(model_alias: str, results: Mapping[str, KnnMetrics]) -> list[dict[str, Any]]:
    return [
        {
            "model": model_alias,
            "label_space": space,
            "accuracy": metrics.accuracy,
            "purity": metrics.purity_mean,
            "purity_macro": metrics.purity_macro,
            "n_sequences": metrics.n_sequences,
            "n_classes": metrics.n_classes,
        }
        for space, metrics in results.items()
    ]


def analyze_rna_type_model(
    protocol: Protocol,
    *,
    model: ModelProtocol,
    records: Sequence[SequenceRecord],
    embeddings: NDArray[Any],
    rfam: Sequence[RfamHit | None],
    output_root: str | Path,
    suite_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute the five exact paper label spaces for one model; write ``rna_type/<alias>/metrics.{json,csv}``."""

    rules = protocol.rna_type
    expected = rules.get("expected_counts")
    if not isinstance(expected, Mapping):
        raise ValueError("rna_type.expected_counts must be a mapping")
    results = evaluate_rna_type_spaces(
        embeddings,
        records,
        rfam=rfam,
        k=int(rules["knn_k"]),
        minimum_count=int(rules["min_type_count"]),
        long_threshold=int(rules["long_original_length_gt"]),
        rfam_top_k=int(rules["rfam_top_k"]),
        expected_counts={str(key): int(value) for key, value in expected.items()},
    )
    output = Path(output_root) / "rna_type" / model.alias
    document = {
        "model": model.alias,
        "revision": model.revision,
        "inference_k": model.k,
        "suite_sha256": suite_sha256,
        "protocol_sha256": protocol.fingerprint,
        "upstream_commit": protocol.upstream_commit,
        "metrics": {space: value.to_dict() for space, value in results.items()},
    }
    write_json_atomic(output / "metrics.json", document)
    write_csv(output / "metrics.csv", _metrics_rows(model.alias, results))
    return document


def evaluate_card(
    protocol: Protocol,
    card: ModelCard,
    *,
    rfam_annotations: str | Path,
    output_dir: str | Path,
    model_path: str | Path | None = None,
    device: str | None = None,
    max_batch_tokens: int = 16384,
    max_batch_size: int = 64,
) -> dict[str, Any]:
    """Score one carded model on the whole RNA-type table in one process, without a suite, shards or manifest.

    The campaign's rules apply: prefix truncation to the card's ``nucleotide_limit``, mean pooling and the protocol's
    five label spaces; the embedding width is read from the model. Writes ``rna_type/<alias>/metrics.{json,csv}``
    (``suite_sha256`` is null), ``rna_type/paper_table.*`` (the paper's rows plus this model's) and
    ``rna_type/rfam_mapping.csv`` (the row-aligned Rfam hits, as ``aggregate`` writes them) under ``output_dir``.
    """
    from riboloop_bench.models import load_model, nucleotide_states

    identity = protocol.data["rna_type_sequences"]
    dataset = protocol.checkout / identity.relative_path
    verify_file(dataset, identity)
    verify_file(rfam_annotations, protocol.data["rfam_annotations"])
    records = load_rna_type_records(dataset, expected_rows=int(identity.rows or 0))
    mapping = rfam_mapping(records, rfam_annotations)
    write_rfam_mapping(records, mapping, Path(output_dir) / "rna_type/rfam_mapping.csv")
    adapter = load_model(card, path=model_path, device=device)
    try:
        width = int(nucleotide_states(adapter, ["ACGT"])[0].shape[1])
        model = ModelProtocol(alias=card.alias, card=card, hidden_size=width)
        embeddings = embed_records(
            AdapterEncoder(adapter, model),
            records,
            token_budget=max_batch_tokens,
            max_batch_size=max_batch_size,
            desc=card.alias,
        )
    finally:
        adapter.close()
    document = analyze_rna_type_model(
        protocol,
        model=model,
        records=records,
        embeddings=embeddings,
        rfam=mapping,
        output_root=output_dir,
    )
    write_rna_type_table(BASELINES / "rna_type_paper.yaml", [document], Path(output_dir) / "rna_type")
    return document
