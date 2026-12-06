from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from riboloop_bench.rnascope.protocol import validation_objective
from riboloop_bench.rnascope.upstream.bridge import _ProtectedEnviron, _ProtectedOS, load_training_function
from riboloop_bench.rnascope.upstream.registry import RNAScopeRegistry


@pytest.mark.upstream
def test_every_patched_trainer_loads_the_renamed_checkpoint_protocol(
    rnascope_upstream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Released trainers resolve tokenizer directories relative to the RNA-Scope root, as the runner does.
    monkeypatch.chdir(rnascope_upstream)
    names = sorted({task.training_function for task in RNAScopeRegistry(rnascope_upstream).tasks()})
    assert len(names) == 15
    for name in names:
        function = load_training_function(rnascope_upstream, name)
        owner = importlib.import_module(function.__module__)
        assert owner.__dict__["TrainingCheckpoint"].__module__ == "riboloop_bench.rnascope.checkpointing"
        assert isinstance(owner.__dict__["os"], _ProtectedOS)
        validation_objective(name)


@pytest.mark.upstream
def test_splicing_logged_species_aliases_match_released_evaluation_order(rnascope_upstream: Path) -> None:
    from riboloop_bench.rnascope.tasks import LOG_SPECIES

    source = (rnascope_upstream / "scripts/function_premrna_splicing_event.py").read_text()
    rice = source.index("enumerate(test_rice_dataloader)")
    ara = source.index("enumerate(test_ara_dataloader)")
    assert rice < source.index("logger.info(f'arabidopsis_Test") < ara
    assert ara < source.index("logger.info(f'oryza_Test")
    assert LOG_SPECIES["splicing"] == {"human": "Homo", "rice": "arabidopsis", "ara": "oryza"}


@pytest.mark.upstream
def test_binary_binding_source_loader_matches_cached_targets(
    rnascope_upstream: Path, tmp_path: Path, monkeypatch
) -> None:
    import json

    from riboloop_bench.rnascope.tasks import sequence_text, target

    monkeypatch.chdir(rnascope_upstream)
    monkeypatch.syspath_prepend(str(rnascope_upstream))
    dataset_class = importlib.import_module("LoadingData.dataset").Interaction_Binary_Binding
    rows = [
        {"sequence": "ACGT" * 30, "label": "1", "split": "train"},
        {"sequence": "G" * 100, "label": "0", "split": "validation"},
        {"sequence": "T" * 100, "label": "0", "split": "train"},
    ]
    path = tmp_path / "binary.json"
    path.write_text(json.dumps(rows))
    dataset = dataset_class(path, "RiboLoop", "train", max_length=100)
    selected = [rows[0], rows[2]]
    assert len(dataset) == 2
    for i, row in enumerate(selected):
        sequence, label = dataset[i]
        assert sequence.upper().replace("T", "U") == sequence_text(row, 100)
        assert int(label) == target(row, "binary")


@pytest.mark.upstream
def test_registry_is_derived_from_all_upstream_configs(rnascope_upstream: Path) -> None:
    registry = RNAScopeRegistry(rnascope_upstream)
    tasks = registry.tasks()
    assert len(tasks) == 15
    assert {task.official_seed for task in tasks} == {42}
    assert {task.downstream_modules for task in tasks} == {("MLP", "CNN", "ResNet")}
    assert (
        "intra-family-test" in next(task for task in tasks if task.config_name == "structure_second_structure").splits
    )
    assert {validation_objective(task.training_function).mode for task in tasks} == {"max", "min"}
    assert validation_objective("training_contact_map").metric == "short_l5"
    assert validation_objective("training_chemical_reactivity").mode == "min"


def test_protected_environment_retains_gpu_and_wandb_credentials() -> None:
    backing = {"CUDA_VISIBLE_DEVICES": "7", "WANDB_API_KEY": "secret"}
    protected = _ProtectedEnviron(backing)
    protected["CUDA_VISIBLE_DEVICES"] = "0"
    protected["WANDB_API_KEY"] = ""
    protected["OTHER"] = "value"
    assert backing == {"CUDA_VISIBLE_DEVICES": "7", "WANDB_API_KEY": "secret", "OTHER": "value"}


def test_upstream_cannot_narrow_a_rocm_only_allocation() -> None:
    backing = {"ROCR_VISIBLE_DEVICES": "0,1"}
    protected = _ProtectedEnviron(backing)
    protected["CUDA_VISIBLE_DEVICES"] = "0"
    assert backing == {"ROCR_VISIBLE_DEVICES": "0,1"}
