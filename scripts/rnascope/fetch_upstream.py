#!/usr/bin/env python3
"""Fetch, correct, and verify the public RNA-Scope source outside version control.

This repository does not include the RNA-Scope release (an anonymous GitHub archive). This script
rebuilds the corrected source that produced our results:

1. Read the official archive (``--archive RNAscope.zip``, checked against the recorded SHA-256) or,
   without ``--archive``, download every file through Anonymous GitHub's read-only file API.
2. Skip model weights and operating-system metadata, redact one inactive private-path comment, and
   apply the exact, guarded corrections below (also recorded as ``patches/rnascope/*.patch``).
3. Write the tree to the git-ignored ``vendor/rnascope-upstream/`` (or ``$RIBOLOOP_RNASCOPE_UPSTREAM``)
   and verify every file against ``configs/rnascope/RNASCOPE_SNAPSHOT.json``.

This script uses only the standard library so it can run before the package is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

SOURCE = "https://anonymous.4open.science/r/RNAscope"
API_ROOT = "https://anonymous.4open.science/api/repo/RNAscope"
USER_AGENT = "riboloop-bench-rnascope-upstream-snapshot/1"
REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ENV = "RIBOLOOP_RNASCOPE_UPSTREAM"
UPSTREAM_DIR = "vendor/rnascope-upstream"
SNAPSHOT_MANIFEST = "configs/rnascope/RNASCOPE_SNAPSHOT.json"
EXCLUDED_SUFFIXES = {".bin", ".ckpt", ".pkl", ".pt", ".pth", ".safetensors"}

PROTOCOL_PATCHES: dict[str, tuple[tuple[bytes, bytes, str], ...]] = {
    "scripts/function_mrna_coding_potential.py": (
        (b"if accuracy < best_accuracy:", b"if accuracy > best_accuracy:", "maximize validation accuracy"),
    ),
    "scripts/function_mrna_ribosome_loading.py": (
        (b"if r2 < best_score:", b"if r2 > best_score:", "maximize validation R2"),
    ),
    "scripts/function_mrna_subcellular_localization.py": (
        (b"if f1 < best_f1:", b"if f1 > best_f1:", "maximize validation F1"),
        (
            b"predicted_classes = torch.argmax(prediction, dim=1)\n"
            b"                all_predictions.extend(predicted_classes.cpu().numpy())",
            b"all_predictions.extend(prediction.cpu().numpy())",
            "preserve multilabel test predictions",
        ),
    ),
    "scripts/function_ncrna_category_classification.py": (
        (
            b"split='vali', max_length=args.model.max_length",
            b"split='validation', max_length=args.model.max_length",
            "use released validation split name",
        ),
        (b"if accuracy < best_accuracy:", b"if accuracy > best_accuracy:", "maximize validation accuracy"),
    ),
    "scripts/function_ncrna_macrorna_subcellular_localization.py": (
        (
            b"if subset_accuracy < best_score:",
            b"if subset_accuracy > best_score:",
            "maximize validation subset accuracy",
        ),
    ),
    "scripts/function_premrna_pas.py": (
        (b"if accuracy < best_accuracy:", b"if accuracy > best_accuracy:", "maximize validation accuracy"),
    ),
    "scripts/function_premrna_splicing_event.py": (
        (b"if f1 < best_f1:", b"if f1 > best_f1:", "maximize validation F1"),
    ),
    "scripts/function_premrna_splicing_site.py": (
        (b"if accuracy < best_accuracy:", b"if accuracy > best_accuracy:", "maximize validation accuracy"),
    ),
    "scripts/interaction_binary_binding.py": ((b"if f1 < best_f1:", b"if f1 > best_f1:", "maximize validation F1"),),
    "scripts/interaction_systematic_binding.py": (
        (b"if f1 < best_f1:", b"if f1 > best_f1:", "maximize validation F1"),
    ),
}

TRAINER_CHECKPOINTS: dict[str, tuple[str, str, str, str]] = {
    "scripts/function_mrna_coding_potential.py": ("best_accuracy", "accuracy", "-inf", ">"),
    "scripts/function_mrna_ribosome_loading.py": ("best_score", "r2", "-inf", ">"),
    "scripts/function_mrna_subcellular_localization.py": ("best_f1", "f1", "-inf", ">"),
    "scripts/function_ncrna_category_classification.py": ("best_accuracy", "accuracy", "-inf", ">"),
    "scripts/function_ncrna_grna.py": ("best_score", "spearman_corr", "-inf", ">"),
    "scripts/function_ncrna_macrorna_subcellular_localization.py": (
        "best_score",
        "subset_accuracy",
        "-inf",
        ">",
    ),
    "scripts/function_premrna_pas.py": ("best_accuracy", "accuracy", "-inf", ">"),
    "scripts/function_premrna_splicing_event.py": ("best_f1", "f1", "-inf", ">"),
    "scripts/function_premrna_splicing_site.py": ("best_accuracy", "accuracy", "-inf", ">"),
    "scripts/interaction_binary_binding.py": ("best_f1", "f1", "-inf", ">"),
    "scripts/interaction_binding_affinity.py": ("best_score", "spearman_corr", "-inf", ">"),
    "scripts/interaction_systematic_binding.py": ("best_f1", "f1", "-inf", ">"),
    "scripts/structure_chemical_reactivity.py": ("best_mae_f1", "mae", "inf", "<"),
    "scripts/structure_contact_map.py": ("best_precision", "short_l5", "-inf", ">"),
    "scripts/structure_second_structure.py": ("best_eval_f1", "f1_score", "-inf", ">"),
}


@dataclass(frozen=True)
class Entry:
    path: str
    size: int
    upstream_blob: str
    status: str
    sha256: str | None = None
    reported_sha_matches_git_blob: bool | None = None
    reason: str | None = None


def _request(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload: bytes = response.read()
            return payload
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"RNA-Scope API returned HTTP {error.code}: {detail}") from error


def _list_directory(path: str) -> list[dict[str, Any]]:
    query = "" if not path else "?" + urllib.parse.urlencode({"path": path})
    payload = json.loads(_request(f"{API_ROOT}/files{query}"))
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected directory response for {path!r}: {payload!r}")
    return payload


def discover_files() -> list[dict[str, Any]]:
    pending = [""]
    files: list[dict[str, Any]] = []
    while pending:
        directory = pending.pop()
        for item in _list_directory(directory):
            parent = str(item.get("path", ""))
            relative = "/".join(part for part in (parent, str(item["name"])) if part)
            if "size" not in item:
                pending.append(relative)
                continue
            files.append(
                {
                    "path": relative,
                    "size": int(item["size"]),
                    "upstream_blob": str(item.get("sha", "")),
                }
            )
    return sorted(files, key=lambda item: str(item["path"]))


def _safe_destination(root: Path, relative: str) -> Path:
    posix_path = PurePosixPath(relative)
    if posix_path.is_absolute() or ".." in posix_path.parts:
        raise ValueError(f"Unsafe upstream path: {relative!r}")
    destination = root.joinpath(*posix_path.parts)
    destination.resolve().relative_to(root.resolve())
    return destination


def _exclusion_reason(path: str) -> str | None:
    pure = PurePosixPath(path)
    if pure.suffix.lower() in EXCLUDED_SUFFIXES:
        return "pretrained model artifact"
    if any(part.startswith("._") or part == ".DS_Store" for part in pure.parts):
        return "operating-system metadata"
    return None


def _git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()  # noqa: S324 - Git object identity.


def _download_file(path: str) -> bytes:
    encoded = urllib.parse.quote(path, safe="/")
    return _request(f"{API_ROOT}/file/{encoded}")


def _sanitize_public_source(path: str, data: bytes) -> tuple[bytes, str | None]:
    """Remove inactive private-path comments without changing executable source."""
    if path != "language_models/RNABERT/utils/bert.py":
        return data, None
    lines = data.decode("utf-8").splitlines(keepends=True)
    changed = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("# sys.path.append(") and "ViennaRNA" in line:
            ending = "\n" if line.endswith("\n") else ""
            lines[index] = "# An optional ViennaRNA path may be supplied by the runtime environment." + ending
            changed = True
    if not changed:
        return data, None
    sanitized = "".join(lines)
    if not sanitized.endswith("\n"):
        sanitized += "\n"
    return sanitized.encode("utf-8"), "inactive private path redacted"


def _apply_protocol_patch(path: str, data: bytes) -> tuple[bytes, str | None]:
    """Apply exact, guarded corrections for released trainer defects."""
    patches = PROTOCOL_PATCHES.get(path, ())
    reasons: list[str] = []
    for old, new, reason in patches:
        if data.count(old) == 1:
            data = data.replace(old, new)
            reasons.append(reason)
        elif data.count(new) != 1:
            raise RuntimeError(f"Unable to locate guarded protocol patch in {path}: {reason}")
    if reasons and not data.endswith(b"\n"):
        data += b"\n"
    return data, "; ".join(f"local patch: {reason}" for reason in reasons) or None


def _apply_checkpoint_patch(path: str, data: bytes) -> tuple[bytes, str | None]:
    """Add one guarded checkpoint/resume protocol to every released trainer."""
    checkpoint = TRAINER_CHECKPOINTS.get(path)
    if checkpoint is None:
        return data, None
    best_name, metric_name, initial, comparison = checkpoint
    text = data.decode("utf-8")

    replacements = (
        (
            "import logging\n",
            "import logging\n\nfrom riboloop_bench.rnascope.checkpointing import TrainingCheckpoint\n",
            "checkpoint import",
        ),
        (
            f"    {best_name} = float('{initial}')\n\n    for epoch in range(args.training.epochs):\n",
            "    checkpoint = TrainingCheckpoint.from_environment(accelerator)\n"
            "    training_state = checkpoint.restore(model, optimizer)\n\n"
            "    for epoch in range(training_state.next_epoch, args.training.epochs):\n"
            "        logging.info(f'epoch: {epoch}')\n",
            "checkpoint restore and resume range",
        ),
        (
            f"        if {metric_name} {comparison} {best_name}:\n"
            f"            {best_name} = {metric_name}\n"
            "            early_stopping = 0\n"
            "        else:\n"
            "            early_stopping += 1\n\n"
            "        if early_stopping > args.training.early_stopping:\n"
            "            break\n",
            f"        checkpoint.record_validation(training_state, epoch=epoch, metric={metric_name})\n"
            "        should_stop = training_state.early_stopping > args.training.early_stopping\n",
            "checkpoint-selected strict early stopping",
        ),
    )
    for old, new, label in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f"Unable to locate guarded {label} in {path}")
        text = text.replace(old, new)

    text = text.rstrip() + (
        "\n\n        checkpoint.save_epoch(\n"
        "            epoch=epoch, model=model, optimizer=optimizer, state=training_state\n"
        "        )\n"
        "        if should_stop:\n"
        "            break\n"
    )
    return text.encode("utf-8"), "local patch: best/latest checkpoint and epoch resume"


def _prepare_vendored_source(path: str, data: bytes) -> tuple[bytes, str | None]:
    data, sanitization = _sanitize_public_source(path, data)
    data, protocol_patch = _apply_protocol_patch(path, data)
    data, checkpoint_patch = _apply_checkpoint_patch(path, data)
    reasons = [reason for reason in (sanitization, protocol_patch, checkpoint_patch) if reason]
    return data, "; ".join(reasons) or None


def fetch(output: Path) -> dict[str, Any]:
    """Build the corrected source from the Anonymous GitHub file API and return its snapshot record."""
    output.mkdir(parents=True, exist_ok=True)
    entries: list[Entry] = []
    for item in discover_files():
        relative = str(item["path"])
        reason = _exclusion_reason(relative)
        if reason:
            entries.append(
                Entry(
                    path=relative,
                    size=int(item["size"]),
                    upstream_blob=str(item["upstream_blob"]),
                    status="excluded",
                    reason=reason,
                )
            )
            continue

        data = _download_file(relative)
        if len(data) != int(item["size"]):
            raise RuntimeError(f"Size mismatch for {relative}: expected {item['size']}, got {len(data)}")
        upstream_blob = str(item["upstream_blob"])
        reported_sha_matches_git_blob = bool(upstream_blob) and _git_blob_sha1(data).startswith(upstream_blob)

        data, sanitization = _prepare_vendored_source(relative, data)
        destination = _safe_destination(output, relative)
        if destination.exists() and destination.read_bytes() != data:
            raise RuntimeError(f"Refusing to overwrite changed snapshot file: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        entries.append(
            Entry(
                path=relative,
                size=len(data),
                upstream_blob=upstream_blob,
                status="vendored",
                sha256=hashlib.sha256(data).hexdigest(),
                reported_sha_matches_git_blob=reported_sha_matches_git_blob,
                reason=sanitization,
            )
        )

    canonical_entries = [asdict(entry) for entry in entries]
    snapshot_id = hashlib.sha256(
        json.dumps(canonical_entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "source": SOURCE,
        "api_root": API_ROOT,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_id": f"sha256:{snapshot_id}",
        "files": canonical_entries,
    }


def archive_sha256(archive: Path) -> str:
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def fetch_archive(archive: Path, output: Path) -> dict[str, Any]:
    """Build the corrected source from a locally downloaded official archive and return its snapshot record."""
    archive_digest = archive_sha256(archive)
    output.mkdir(parents=True, exist_ok=True)
    entries: list[Entry] = []
    with zipfile.ZipFile(archive) as source_zip:
        infos = sorted((info for info in source_zip.infolist() if not info.is_dir()), key=lambda info: info.filename)
        for info in infos:
            relative = PurePosixPath(info.filename).as_posix().lstrip("./")
            _safe_destination(output, relative)
            reason = _exclusion_reason(relative)
            if reason:
                entries.append(
                    Entry(
                        path=relative,
                        size=info.file_size,
                        upstream_blob="",
                        status="excluded",
                        reason=reason,
                    )
                )
                continue

            data = source_zip.read(info)
            if len(data) != info.file_size:
                raise RuntimeError(f"Size mismatch for {relative}: expected {info.file_size}, got {len(data)}")
            data, sanitization = _prepare_vendored_source(relative, data)
            destination = _safe_destination(output, relative)
            if destination.exists() and destination.read_bytes() != data:
                raise RuntimeError(f"Refusing to overwrite changed snapshot file: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            entries.append(
                Entry(
                    path=relative,
                    size=len(data),
                    upstream_blob="",
                    status="vendored",
                    sha256=hashlib.sha256(data).hexdigest(),
                    reason=sanitization,
                )
            )

    canonical_entries = [asdict(entry) for entry in entries]
    snapshot_id = hashlib.sha256(
        json.dumps(canonical_entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "source": SOURCE,
        "source_archive": archive.name,
        "source_archive_sha256": archive_digest,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_id": f"sha256:{snapshot_id}",
        "files": canonical_entries,
    }


def write_manifest(manifest: dict[str, Any], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def compare_with_record(generated: dict[str, Any], record: dict[str, Any]) -> list[str]:
    """Compare the vendored files of a fresh build with the committed snapshot record."""

    def vendored(manifest: dict[str, Any]) -> dict[str, str | None]:
        return {entry["path"]: entry.get("sha256") for entry in manifest["files"] if entry["status"] == "vendored"}

    built, expected = vendored(generated), vendored(record)
    problems = [f"missing from source: {path}" for path in sorted(set(expected) - set(built))]
    problems.extend(f"not in snapshot record: {path}" for path in sorted(set(built) - set(expected)))
    problems.extend(
        f"checksum mismatch: {path}" for path in sorted(set(built) & set(expected)) if built[path] != expected[path]
    )
    return problems


def verify(output: Path, manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text())
    problems: list[str] = []
    vendored = {entry["path"]: entry for entry in manifest["files"] if entry["status"] == "vendored"}
    for relative, entry in vendored.items():
        destination = _safe_destination(output, relative)
        if not destination.is_file():
            problems.append(f"missing: {relative}")
            continue
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            problems.append(f"checksum mismatch: {relative}")

    actual = {
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix.lower() not in {".pyc", ".pyo"}
    }
    extras = sorted(actual - set(vendored))
    problems.extend(f"untracked snapshot file: {relative}" for relative in extras)
    if problems:
        raise RuntimeError("Upstream verification failed:\n" + "\n".join(problems))


def default_output() -> Path:
    override = os.environ.get(UPSTREAM_ENV, "").strip()
    return Path(override).expanduser() if override else REPO_ROOT / UPSTREAM_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--upstream",
        type=Path,
        default=None,
        help=f"The source tree to write or verify (default: ${UPSTREAM_ENV} or <repo>/{UPSTREAM_DIR})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / SNAPSHOT_MANIFEST,
        help=f"Committed snapshot checksum record (default: <repo>/{SNAPSHOT_MANIFEST})",
    )
    parser.add_argument("--archive", type=Path, help="Official RNA-Scope source archive (RNAscope.zip)")
    parser.add_argument("--verify", action="store_true", help="Check an existing extraction only; change nothing")
    parser.add_argument(
        "--skip-archive-checksum",
        action="store_true",
        help="Accept an archive whose container bytes differ; every extracted file is still verified",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        help="Write the generated snapshot record here instead of verifying against --manifest (maintainers)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output: Path = args.upstream if args.upstream is not None else default_output()
    try:
        if args.verify:
            verify(output, args.manifest)
            record = json.loads(args.manifest.read_text())
            print(json.dumps({"snapshot_id": record["snapshot_id"], "status": "verified"}, sort_keys=True))
            return 0
        record = None if args.write_manifest else json.loads(args.manifest.read_text())
        if args.archive:
            expected_digest = None if record is None else record.get("source_archive_sha256")
            if expected_digest and not args.skip_archive_checksum and archive_sha256(args.archive) != expected_digest:
                raise RuntimeError(
                    "RNA-Scope archive SHA-256 does not match the snapshot record; "
                    "pass --skip-archive-checksum to rely on per-file verification"
                )
            generated = fetch_archive(args.archive, output)
        else:
            generated = fetch(output)
        if args.write_manifest:
            write_manifest(generated, args.write_manifest)
            verify(output, args.write_manifest)
            print(json.dumps({"snapshot_id": generated["snapshot_id"], "status": "recorded"}, sort_keys=True))
            return 0
        if record is None:
            raise RuntimeError("A snapshot record is required for verification")
        problems = compare_with_record(generated, record)
        if problems:
            raise RuntimeError("RNA-Scope source does not match the snapshot record:\n" + "\n".join(problems))
        verify(output, args.manifest)
        print(json.dumps({"snapshot_id": record["snapshot_id"], "status": "fetched"}, sort_keys=True))
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
