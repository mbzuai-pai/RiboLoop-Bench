"""Derive RNA-Scope tasks from the fetched, checksum-pinned upstream source instead of duplicating them."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from riboloop_bench.common.config import load_yaml
from riboloop_bench.common.provenance import sha256_file
from riboloop_bench.rnascope.paths import require_upstream
from riboloop_bench.rnascope.paths import snapshot_manifest as default_snapshot_manifest


@dataclass(frozen=True)
class TaskDefinition:
    config_name: str
    task: str
    subtask: str
    config_path: str
    wrapper_entrypoint: str
    training_function: str
    training_module: str
    official_seed: int
    downstream_modules: tuple[str, ...]
    splits: tuple[str, ...]
    evaluation_subsets: tuple[str, ...]
    data_keys: tuple[str, ...]
    config_sha256: str


class RNAScopeRegistry:
    """Read task definitions, splits, modules, and seeds from RNA-Scope source.

    Args:
        upstream_root: Fetched RNA-Scope source directory.
        snapshot_manifest: Committed snapshot checksum record; defaults to
            ``configs/rnascope/RNASCOPE_SNAPSHOT.json`` in this repository.
    """

    def __init__(self, upstream_root: Path, snapshot_manifest: Path | None = None):
        self.upstream_root = upstream_root.resolve()
        self.snapshot_manifest = default_snapshot_manifest() if snapshot_manifest is None else snapshot_manifest

    def snapshot_id(self) -> str:
        manifest = self.snapshot_manifest
        payload = json.loads(manifest.read_text())
        value = payload.get("snapshot_id")
        if not isinstance(value, str):
            raise ValueError(f"Missing snapshot_id in {manifest}")
        return value

    def tasks(self) -> list[TaskDefinition]:
        require_upstream(self.upstream_root)
        wrappers = self._parse_train_wrappers()
        training_modules = self._parse_training_modules()
        definitions: list[TaskDefinition] = []
        for config_path in sorted((self.upstream_root / "configs").glob("*.yaml")):
            config_name = config_path.stem
            if config_name not in wrappers:
                raise ValueError(f"RNA-Scope config has no train.py wrapper: {config_name}")
            wrapper, training_function = wrappers[config_name]
            module_name = training_modules.get(training_function)
            if module_name is None:
                raise ValueError(f"Unable to resolve the module for {training_function}")
            payload = load_yaml(config_path)
            task_config = payload.get("task", {})
            if not isinstance(task_config, dict):
                raise ValueError(f"Invalid task section: {config_path}")
            family, subtask = config_name.split("_", 1)
            splits, subsets = self._parse_splits(self.upstream_root / "scripts" / f"{module_name}.py")
            definitions.append(
                TaskDefinition(
                    config_name=config_name,
                    task=family,
                    subtask=subtask,
                    config_path=config_path.relative_to(self.upstream_root).as_posix(),
                    wrapper_entrypoint=wrapper,
                    training_function=training_function,
                    training_module=module_name,
                    official_seed=int(payload["seed"]),
                    downstream_modules=self._parse_modules(config_path),
                    splits=splits,
                    evaluation_subsets=subsets,
                    data_keys=tuple(sorted(key for key in task_config if key.startswith("data_path"))),
                    config_sha256=sha256_file(config_path),
                )
            )
        return definitions

    def audit(self) -> dict[str, Any]:
        tasks = self.tasks()
        return {
            "upstream_snapshot": self.snapshot_id(),
            "task_count": len(tasks),
            "official_seeds": sorted({task.official_seed for task in tasks}),
            "tasks": [
                {
                    "config_name": task.config_name,
                    "task": task.task,
                    "subtask": task.subtask,
                    "training_function": task.training_function,
                    "downstream_modules": list(task.downstream_modules),
                    "splits": list(task.splits),
                    "evaluation_subsets": list(task.evaluation_subsets),
                    "official_seed": task.official_seed,
                }
                for task in tasks
            ],
        }

    def _parse_train_wrappers(self) -> dict[str, tuple[str, str]]:
        tree = ast.parse((self.upstream_root / "train.py").read_text())
        wrappers: dict[str, tuple[str, str]] = {}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            config_name: str | None = None
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                for keyword in decorator.keywords:
                    if keyword.arg == "config_name" and isinstance(keyword.value, ast.Constant):
                        config_name = str(keyword.value.value)
            if config_name is None:
                continue
            called = [
                call.func.id
                for call in ast.walk(node)
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            ]
            training = next((name for name in called if name.startswith("training_")), None)
            if training is None:
                raise ValueError(f"No training call found in RNA-Scope wrapper {node.name}")
            wrappers[config_name] = (node.name, training)
        return wrappers

    def _parse_training_modules(self) -> dict[str, str]:
        tree = ast.parse((self.upstream_root / "scripts" / "__init__.py").read_text())
        mapping: dict[str, str] = {}
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            for alias in node.names:
                if alias.name.startswith("training_"):
                    mapping[alias.asname or alias.name] = node.module
        return mapping

    @staticmethod
    def _parse_modules(config_path: Path) -> tuple[str, ...]:
        match = re.search(r"module_type:[^\n]*Choose between (\[[^\]]+\])", config_path.read_text())
        if match is None:
            raise ValueError(f"No official downstream-module list in {config_path}")
        values = ast.literal_eval(match.group(1))
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ValueError(f"Invalid downstream-module list in {config_path}")
        return tuple(values)

    @staticmethod
    def _parse_splits(script_path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
        tree = ast.parse(script_path.read_text())
        splits: set[str] = set()
        subsets: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if not isinstance(keyword.value, ast.Constant) or not isinstance(keyword.value.value, str):
                    continue
                if keyword.arg == "split":
                    splits.add(keyword.value.value)
                elif keyword.arg in {"species_name", "test_dataset_name"}:
                    subsets.add(keyword.value.value)
        return tuple(sorted(splits)), tuple(sorted(subsets))
