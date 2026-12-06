"""The campaign commands: audit and stage the inputs, check models, generate and run units, aggregate.

``cli.py`` parses the options; each function here takes the parsed namespace and returns the exit status.
Reports go to stdout as key-sorted JSON and never carry a host path.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections.abc import Mapping
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from riboloop_bench.common.download import materialize_file
from riboloop_bench.common.io import write_atomic, write_json_atomic
from riboloop_bench.common.provenance import sha256_file
from riboloop_bench.models.spec import ModelSpec
from riboloop_bench.rnagym.assays import (
    AssayReference,
    assay_table_path,
    load_assay_table,
    load_reference_sheet,
)
from riboloop_bench.rnagym.config import load_models, load_protocol, load_suite
from riboloop_bench.rnagym.manifest import generate_units, load_manifest, write_execution_plan, write_manifest
from riboloop_bench.rnagym.provenance import audit_upstream, environment_report, summarize_audit

PROBE_SEQUENCE = "GGCUAGCUAGGUCAGUAGCUUAGCAUCGAUCGAUCGAUUAGCUAGCUAGCUAGCUAGCAUCG"
"""The synthetic RNA `check-runtime --models` scores once per model (one ``G1A`` substitution for masked models)."""


def _report(payload: Mapping[str, Any], output: Path | None = None) -> None:
    """Print a JSON report and, when asked, write the same bytes to ``output``."""
    print(json.dumps(payload, indent=2, sort_keys=True))
    if output:
        write_json_atomic(output, payload)


def audit(args: argparse.Namespace) -> int:
    """Verify the pinned RNAGym checkout (commit and shipped inputs) against the protocol."""
    protocol = load_protocol(args.protocol)
    result = audit_upstream(protocol, args.upstream)
    _report(summarize_audit(result, {"protocol_sha256": protocol.fingerprint}), args.output)
    return 0 if result.ok else 1


def _extract_tables(archive: Path, assays_dir: Path) -> int:
    """Extract each variant table of ``archive`` into ``assays_dir`` itself (the archive keeps them in ``assays/``)."""
    with zipfile.ZipFile(archive) as bundle:
        tables = [
            member
            for member in bundle.infolist()
            if not member.is_dir() and PurePosixPath(member.filename).suffix in (".csv", ".parquet")
        ]
        for member in tables:
            target = assays_dir / PurePosixPath(member.filename).name
            write_atomic(target, partial(Path.write_bytes, data=bundle.read(member)))
    return len(tables)


def prepare(args: argparse.Namespace) -> int:
    """Stage the RNAGym variant tables and write, or verify, their checksum lock.

    The lock binds a campaign to a byte-exact copy of the assay distribution. It is written once
    on a networked host and verified on every later one, so re-downloaded or partially extracted
    data cannot silently change a result.
    """
    protocol = load_protocol(args.protocol)
    references = load_reference_sheet(
        protocol.reference_sheet_path(args.upstream), expected_rows=protocol.expected_assays
    )
    if args.archive:
        if protocol.processed_assays is None:
            raise SystemExit("the protocol declares no distribution.processed_assays archive")
        archive = materialize_file(protocol.processed_assays, args.archive)
        count = _extract_tables(archive, args.assays_dir)
        print(f"[ok  ] {archive.name} verified; {count} tables extracted into {args.assays_dir.name}")

    entries: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for reference in references:
        path = assay_table_path(args.assays_dir, reference.dms_id)
        if path is None:
            missing.append(reference.dms_id)
            continue
        entries[reference.dms_id] = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "variants": len(load_assay_table(path)),
            "rna_type": reference.rna_type,
            "reference_length": reference.length,
        }

    if args.verify:
        if not args.lock.is_file():
            print(json.dumps({"state": "failed", "reason": "no lock file"}, indent=2))
            return 1
        recorded = json.loads(args.lock.read_text(encoding="utf-8"))
        drift = [
            dms_id
            for dms_id, entry in recorded.get("assays", {}).items()
            if entries.get(dms_id, {}).get("sha256") != entry.get("sha256")
        ]
        _report({"state": "failed" if drift else "verified", "drift": drift[:20]})
        return 1 if drift else 0

    lock = {
        "schema_version": 1,
        "protocol_sha256": protocol.fingerprint,
        "expected_assays": protocol.expected_assays,
        "present_assays": len(entries),
        "missing_assays": missing,
        "assays": entries,
    }
    write_json_atomic(args.lock, lock)
    _report(
        {
            "state": "incomplete" if missing else "locked",
            "present_assays": len(entries),
            "missing_assays": missing,
            "total_variants": sum(entry["variants"] for entry in entries.values()),
        }
    )
    return 1 if missing else 0


def _probe(spec: ModelSpec, device: str | None) -> dict[str, Any]:
    """Load one model, score one synthetic variant, and report the outcome instead of raising."""
    from riboloop_bench.models import build_adapter
    from riboloop_bench.rnagym.scoring import AUTOREGRESSIVE, prepare_masked_jobs

    record: dict[str, Any] = {"alias": spec.alias, "status": spec.status, "scoring_mode": spec.scoring_mode}
    try:
        adapter: Any = build_adapter(spec, device=device)
    except Exception as error:  # noqa: BLE001 - a probe reports failure rather than raising
        record.update({"loaded": False, "error_type": type(error).__name__, "error": str(error)[:400]})
        return record
    try:
        if spec.scoring_mode == AUTOREGRESSIVE:
            values = adapter.score_sequences([PROBE_SEQUENCE.replace("U", "T")])
        else:
            reference = AssayReference(
                dms_id="probe",
                rna_type="Ribozyme",
                reference_sequence=PROBE_SEQUENCE,
                raw_length=len(PROBE_SEQUENCE),
                replaced_characters=0,
            )
            jobs, _, _ = prepare_masked_jobs(reference, ["G1A"], spec.nucleotide_limit)
            values = adapter.score_masked_batch(jobs)
        record.update({"loaded": True, "probe_score": None if not values else float(values[0])})
        record["adapter"] = adapter.safe_metadata()
    except Exception as error:  # noqa: BLE001 - a probe reports failure rather than raising
        record.update({"loaded": True, "scored": False, "error_type": type(error).__name__, "error": str(error)[:400]})
    finally:
        adapter.close()
    return record


def check_runtime(args: argparse.Namespace) -> int:
    """Report the runtime and the registry's statuses; probe the models named by ``--models``.

    A probe is what turns a registry entry marked ``preflight_required`` into a recorded fact.
    """
    registry = load_models(args.registry)
    summary: dict[str, Any] = {
        "runtime": environment_report(),
        "registry": {
            "models_sha256": registry.fingerprint,
            "declared": len(registry.models),
            "enabled": [model.alias for model in registry.enabled()],
            "preflight_required": [model.alias for model in registry.models if model.status == "preflight_required"],
            "unavailable": [model.alias for model in registry.models if model.status == "unavailable"],
        },
    }
    if args.models:
        summary["probes"] = [_probe(registry.get(alias), args.device) for alias in args.models]
    _report(summary, args.output)
    failed = [probe for probe in summary.get("probes", []) if not probe.get("loaded") or probe.get("scored") is False]
    return 1 if failed else 0


def manifest(args: argparse.Namespace) -> int:
    """Write a suite's unit manifest and serial execution plan, then print their fingerprints."""
    suite = load_suite(args.suite)
    units = generate_units(suite)
    _report(
        {
            "suite": suite.name,
            "suite_sha256": suite.fingerprint,
            "protocol_sha256": suite.protocol.fingerprint,
            "models_sha256": suite.registry.fingerprint,
            "upstream_commit": suite.protocol.upstream_commit,
            "units": len(units),
            "models": list(suite.model_aliases),
            "manifest": write_manifest(units, args.output).name,
            "plan": write_execution_plan(units, args.plan).name,
        }
    )
    return 0


def run(args: argparse.Namespace) -> int:
    """Run the selected units of a manifest serially and print one outcome per unit."""
    from riboloop_bench.rnagym.worker import load_batch_overrides, run_units

    overrides = load_batch_overrides(args.batch_sizes)
    suite = load_suite(args.suite)
    units = load_manifest(args.manifest)
    if args.index is not None:
        if not 0 <= args.index < len(units):
            raise SystemExit(f"--index {args.index} is outside 0..{len(units) - 1}")
        units = [units[args.index]]
    if args.models:
        units = [unit for unit in units if unit.model_alias in set(args.models)]
    outcomes = run_units(
        suite,
        units,
        upstream=args.upstream,
        run_dir=args.run_dir,
        assays_dir=args.assays_dir,
        device=args.device,
        require_single_gpu=args.require_single_gpu,
        batch_overrides=overrides,
        skip_existing=not args.rescore,
    )
    complete = sum(1 for outcome in outcomes if outcome["state"] == "complete")
    _report({"units": len(outcomes), "complete": complete, "failed": len(outcomes) - complete, "outcomes": outcomes})
    return 0 if complete == len(outcomes) else 1


def aggregate(args: argparse.Namespace) -> int:
    """Combine predictions, compute the RNAGym metrics, and write the leaderboard tables.

    Aggregation is gated on complete, fingerprint-matching unit states unless ``--allow-partial``
    asks for a snapshot, which is labelled partial and leaves every unmeasured cell a placeholder.
    """
    from riboloop_bench.rnagym.collection import (
        collect_combined,
        complete_unit_aliases,
        load_combined,
        require_units_complete,
    )
    from riboloop_bench.rnagym.metrics import assay_level_table
    from riboloop_bench.rnagym.tables import write_tables

    suite = load_suite(args.suite)
    units = load_manifest(args.manifest)
    if not args.allow_partial:
        require_units_complete(units, args.run_dir)
    references = load_reference_sheet(
        suite.protocol.reference_sheet_path(args.upstream), expected_rows=suite.protocol.expected_assays
    )
    if suite.assay_limit:
        references = references[: suite.assay_limit]

    models = list(suite.models())
    if args.allow_partial:
        # Predictions are written per assay as a unit progresses, so their presence proves work
        # started, not that a unit finished; a partial snapshot uses only complete units.
        finished = complete_unit_aliases(units, args.run_dir)
        if not any(model.alias in finished for model in models):
            started = [
                model.alias for model in models if any((args.run_dir / "predictions" / model.alias).glob("*.csv"))
            ]
            _report(
                {
                    "state": "failed",
                    "reason": "no unit reached a complete state; a partial snapshot needs at least one",
                    "models_with_predictions": started,
                }
            )
            return 1
        models = [model for model in models if model.alias in finished]

    combined_dir = args.run_dir / "combined"
    collection = collect_combined(
        references,
        models,
        assays_dir=args.assays_dir,
        run_dir=args.run_dir,
        destination=combined_dir,
        join=args.join,
    )
    frames = load_combined(combined_dir, references)
    if not frames:
        _report({"state": "failed", "reason": "no combined assays", "collection": collection})
        return 1

    rna_types = {reference.dms_id: reference.rna_type for reference in references}
    score_columns = [model.score_column for model in models]
    aliases = [model.alias for model in models]
    written = write_tables(
        assay_level_table(frames, rna_types, score_columns),
        args.output_dir,
        expected_assays=len(references),
        model_order=score_columns,
        highlight=[alias for alias in aliases if alias.lower().startswith("riboloop")],
        provenance={
            "suite": suite.name,
            "suite_sha256": suite.fingerprint,
            "protocol_sha256": suite.protocol.fingerprint,
            "models_sha256": suite.registry.fingerprint,
            "upstream_commit": suite.protocol.upstream_commit,
            "models": aliases,
            "partial": bool(args.allow_partial),
            "collection": collection,
        },
    )
    _report(
        {
            "state": "aggregated",
            "partial": bool(args.allow_partial),
            "assays": len(frames),
            "models": aliases,
            "artifacts": {name: path.name for name, path in written.items()},
        }
    )
    return 0
