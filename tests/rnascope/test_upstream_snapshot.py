from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from riboloop_bench.common.paths import repository_root
from riboloop_bench.rnascope import paths

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_DIR = REPO_ROOT / "patches" / "rnascope"


def _fetch_module():
    script = REPO_ROOT / "scripts" / "rnascope" / "fetch_upstream.py"
    spec = importlib.util.spec_from_file_location("fetch_upstream", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_snapshot_verifier_ignores_python_cache_but_rejects_source_extra(tmp_path: Path) -> None:
    module = _fetch_module()
    output = tmp_path / "upstream"
    source = output / "package" / "module.py"
    source.parent.mkdir(parents=True)
    source.write_text("value = 1\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": "package/module.py",
                        "status": "vendored",
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    }
                ]
            }
        )
    )
    cache = output / "package" / "__pycache__" / "module.cpython-312.pyc"
    cache.parent.mkdir()
    cache.write_bytes(b"runtime cache")
    module.verify(output, manifest)

    extra = output / "package" / "extra.py"
    extra.write_text("unexpected = True\n")
    with pytest.raises(RuntimeError, match="untracked snapshot file: package/extra.py"):
        module.verify(output, manifest)


def test_snapshot_builder_applies_all_guarded_category_patches() -> None:
    module = _fetch_module()
    source = b"dataset(split='vali', max_length=args.model.max_length)\nif accuracy < best_accuracy:\n"
    patched, reason = module._apply_protocol_patch(
        "scripts/function_ncrna_category_classification.py",
        source,
    )
    assert b"split='validation'" in patched
    assert b"if accuracy > best_accuracy:" in patched
    assert patched.endswith(b"\n")
    assert reason == "local patch: use released validation split name; local patch: maximize validation accuracy"


def test_snapshot_builder_preserves_multilabel_test_predictions() -> None:
    module = _fetch_module()
    source = (
        b"if f1 < best_f1:\n"
        b"                predicted_classes = torch.argmax(prediction, dim=1)\n"
        b"                all_predictions.extend(predicted_classes.cpu().numpy())\n"
    )
    patched, reason = module._apply_protocol_patch(
        "scripts/function_mrna_subcellular_localization.py",
        source,
    )
    assert b"if f1 > best_f1:" in patched
    assert b"torch.argmax" not in patched
    assert b"all_predictions.extend(prediction.cpu().numpy())" in patched
    assert reason is not None and "preserve multilabel test predictions" in reason


def test_snapshot_builder_rejects_unrecognized_patch_target() -> None:
    module = _fetch_module()
    with pytest.raises(RuntimeError, match="guarded protocol patch"):
        module._apply_protocol_patch(
            "scripts/function_ncrna_category_classification.py",
            b"dataset(split='unexpected')",
        )


def test_snapshot_builder_adds_guarded_resumable_checkpoint_protocol() -> None:
    module = _fetch_module()
    source = b"""import logging

def training_binding_affinity(args):
    early_stopping = 0
    best_score = float('-inf')

    for epoch in range(args.training.epochs):
        if spearman_corr > best_score:
            best_score = spearman_corr
            early_stopping = 0
        else:
            early_stopping += 1

        if early_stopping > args.training.early_stopping:
            break

        logger.info(f'Test spearman: {spearman_corr:.4f}')
"""
    patched, reason = module._apply_checkpoint_patch("scripts/interaction_binding_affinity.py", source)
    text = patched.decode()
    assert "TrainingCheckpoint" in text
    assert "range(training_state.next_epoch, args.training.epochs)" in text
    assert "checkpoint.record_validation(training_state, epoch=epoch, metric=spearman_corr)" in text
    assert "training_state.early_stopping > args.training.early_stopping" in text
    assert text.index("logger.info(f'Test spearman") < text.index("checkpoint.save_epoch")
    assert text.rstrip().endswith("break")
    assert reason == "local patch: best/latest checkpoint and epoch resume"


def test_recorded_validation_split_patch_is_applicable(tmp_path: Path) -> None:
    patch_binary = shutil.which("patch")
    if patch_binary is None:
        pytest.skip("the system patch utility is unavailable")

    source = tmp_path / "scripts" / "function_ncrna_category_classification.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n" * 43 + "    eval_data = ncRNA_Category_Classification(data_path=args.task.data_path, "
        "model_name=args.model.model_name, split='vali', max_length=args.model.max_length)\n"
    )
    patch_file = PATCH_DIR / "0001-ncrna-category-validation-split.patch"
    completed = subprocess.run(
        [patch_binary, "--batch", "-p1", "-d", str(tmp_path)],
        input=patch_file.read_text(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "split='validation'" in source.read_text()


def _record() -> dict[str, object]:
    return json.loads((REPO_ROOT / paths.SNAPSHOT_MANIFEST).read_text())


def _patched_targets(patch_file: Path) -> set[str]:
    return {
        line.removeprefix("+++ b/").split("\t")[0]
        for line in patch_file.read_text().splitlines()
        if line.startswith("+++ b/")
    }


def test_fetch_script_locations_match_package_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = _fetch_module()
    assert module.UPSTREAM_ENV == paths.UPSTREAM_ENV
    assert module.UPSTREAM_DIR == paths.UPSTREAM_DIR
    assert module.SNAPSHOT_MANIFEST == paths.SNAPSHOT_MANIFEST
    assert repository_root() == module.REPO_ROOT
    monkeypatch.delenv(paths.UPSTREAM_ENV, raising=False)
    assert module.default_output() == REPO_ROOT / "vendor" / "rnascope-upstream"
    monkeypatch.setenv(paths.UPSTREAM_ENV, str(tmp_path / "elsewhere"))
    assert module.default_output() == tmp_path / "elsewhere"
    assert paths.upstream_root() == tmp_path / "elsewhere"


def test_snapshot_record_is_self_consistent_and_covers_every_patched_trainer() -> None:
    module = _fetch_module()
    record = _record()
    files = record["files"]
    assert isinstance(files, list)
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    assert record["snapshot_id"] == f"sha256:{hashlib.sha256(canonical).hexdigest()}"
    statuses = [entry["status"] for entry in files]
    assert statuses.count("vendored") == 131
    assert statuses.count("excluded") == 7
    reasons = {entry["path"]: entry.get("reason") or "" for entry in files}
    for path in module.TRAINER_CHECKPOINTS:
        assert "best/latest checkpoint and epoch resume" in reasons[path]
    assert reasons["language_models/RNABERT/utils/bert.py"] == "inactive private path redacted"
    assert all(entry["sha256"] is None for entry in files if entry["status"] == "excluded")


def test_patch_series_targets_exactly_the_corrected_trainers() -> None:
    module = _fetch_module()
    series = sorted(PATCH_DIR.glob("*.patch"))
    assert [patch.name[:4] for patch in series] == ["0001", "0002", "0003", "0004"]
    targets = set().union(*(_patched_targets(patch) for patch in series))
    assert targets == set(module.PROTOCOL_PATCHES) | set(module.TRAINER_CHECKPOINTS)
    checkpoint_patch = PATCH_DIR / "0004-resumable-best-latest-checkpoints.patch"
    assert _patched_targets(checkpoint_patch) == set(module.TRAINER_CHECKPOINTS)
    text = checkpoint_patch.read_text()
    assert text.count("+from riboloop_bench.rnascope.checkpointing import TrainingCheckpoint") == 15
    assert "riboloop_rnascope" not in "".join(patch.read_text() for patch in series)


def test_build_comparison_reports_missing_extra_and_changed_files() -> None:
    module = _fetch_module()
    record = {
        "files": [
            {"path": "same.py", "status": "vendored", "sha256": "a"},
            {"path": "changed.py", "status": "vendored", "sha256": "b"},
            {"path": "missing.py", "status": "vendored", "sha256": "c"},
            {"path": "weights.pt", "status": "excluded", "sha256": None},
        ]
    }
    generated = {
        "files": [
            {"path": "same.py", "status": "vendored", "sha256": "a"},
            {"path": "changed.py", "status": "vendored", "sha256": "B"},
            {"path": "extra.py", "status": "vendored", "sha256": "d"},
        ]
    }
    assert module.compare_with_record(generated, record) == [
        "missing from source: missing.py",
        "not in snapshot record: extra.py",
        "checksum mismatch: changed.py",
    ]
    assert module.compare_with_record(record, record) == []


@pytest.mark.upstream
def test_fetched_upstream_matches_snapshot_record(rnascope_upstream: Path) -> None:
    _fetch_module().verify(rnascope_upstream, REPO_ROOT / paths.SNAPSHOT_MANIFEST)


@pytest.mark.upstream
def test_archive_build_reproduces_snapshot_record(rnascope_archive: Path, tmp_path: Path) -> None:
    module = _fetch_module()
    record = _record()
    assert module.archive_sha256(rnascope_archive) == record["source_archive_sha256"]
    generated = module.fetch_archive(rnascope_archive, tmp_path / "upstream")
    assert module.compare_with_record(generated, record) == []
    assert generated["snapshot_id"] == record["snapshot_id"]
    module.verify(tmp_path / "upstream", REPO_ROOT / paths.SNAPSHOT_MANIFEST)


@pytest.mark.upstream
def test_patch_series_reproduces_corrected_trainers(rnascope_archive: Path, tmp_path: Path) -> None:
    patch_binary = shutil.which("patch")
    if patch_binary is None:
        pytest.skip("the system patch utility is unavailable")
    module = _fetch_module()
    with zipfile.ZipFile(rnascope_archive) as archive:
        archive.extractall(tmp_path)
    for patch_file in sorted(PATCH_DIR.glob("*.patch")):
        completed = subprocess.run(
            [patch_binary, "--batch", "-p1", "-d", str(tmp_path)],
            input=patch_file.read_text(),
            text=True,
            capture_output=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
    expected = {entry["path"]: entry["sha256"] for entry in _record()["files"]}
    for path in set(module.PROTOCOL_PATCHES) | set(module.TRAINER_CHECKPOINTS):
        assert hashlib.sha256((tmp_path / path).read_bytes()).hexdigest() == expected[path], path
