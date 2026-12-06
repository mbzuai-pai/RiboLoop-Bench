"""Distribute the training units of one or more models across independent GPU tasks.

Each model has 16 units (one bpRNA, five ArchiveII folds, nine ArchiveII family holdouts, one
PDB-RNA). Units are assigned greedily by estimated cost (bpRNA 4.0, ArchiveII k-fold 1.2,
family holdout 1.0, PDB-RNA 0.1) to the least-loaded task, so the assignment is deterministic
for a given task count and model list. Run one process per task index, e.g. as a scheduler array job.

``tracks`` picks the units: ``standard`` (the 16 released units per model, the default), ``stacked`` (the two
optional ``stacked-<level>`` units, weighted 6.0 as an estimate) or ``all``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from riboloop_bench.folding.config import FAMILIES, MODELS, STACKED_UNITS, TRACKS, load_config, training_defaults
from riboloop_bench.folding.units import run_unit

Unit = tuple[str, str, str | None]

UNIT_WEIGHTS = {
    "bprna": 4.0,
    "archiveii-kfold": 1.2,
    "archiveii-famfold": 1.0,
    "pdb-rna": 0.1,
    **dict.fromkeys(STACKED_UNITS, 6.0),
}


def all_units(models: Sequence[str] = MODELS, tracks: str = "standard") -> list[Unit]:
    """Return every ``(model, unit, fold)`` of the chosen tracks for the given models.

    Raises:
        ValueError: If ``tracks`` is not one of :data:`~riboloop_bench.folding.config.TRACKS`.
    """
    if tracks not in TRACKS:
        raise ValueError(f"Unknown tracks {tracks!r}; known: {', '.join(TRACKS)}")
    units: list[Unit] = []
    for model in models:
        if tracks in ("standard", "all"):
            units.append((model, "bprna", None))
            units.extend((model, "archiveii-kfold", str(fold)) for fold in range(5))
            units.extend((model, "archiveii-famfold", family) for family in FAMILIES)
            units.append((model, "pdb-rna", None))
        if tracks in ("stacked", "all"):
            units.extend((model, unit, None) for unit in STACKED_UNITS)
    return units


def assigned_units(num_tasks: int, models: Sequence[str] = MODELS, tracks: str = "standard") -> list[list[Unit]]:
    """Assign every unit of the chosen tracks to exactly one of ``num_tasks`` tasks, balancing estimated cost."""
    bins: list[list[Unit]] = [[] for _ in range(num_tasks)]
    loads = [0.0] * num_tasks
    units = sorted(all_units(models, tracks), key=lambda unit: UNIT_WEIGHTS[unit[1]], reverse=True)
    for unit in units:
        task = min(range(num_tasks), key=lambda index: (loads[index], index))
        bins[task].append(unit)
        loads[task] += UNIT_WEIGHTS[unit[1]]
    return bins


def run_task(
    task_index: int,
    num_tasks: int,
    run_dir: Path,
    *,
    models: Sequence[str] = MODELS,
    tracks: str = "standard",
    stacked_splits: Path | None = None,
    require_gpu: bool = True,
    upstream: Path | None = None,
    config_file: Path | None = None,
    dry_run: bool = False,
) -> None:
    """Run every unit assigned to task ``task_index`` with the registry's training settings (``dry_run``: list them)."""
    assigned = assigned_units(num_tasks, models, tracks)[task_index]
    if dry_run:
        for model, unit, fold in assigned:
            print(f"model={model} unit={unit} fold={fold}")
        return
    training = training_defaults(load_config(config_file))
    for model, unit, fold in assigned:
        run_unit(
            model,
            unit,
            fold,
            run_dir,
            batch_size=training["batch_size"],
            epochs=training["epochs"],
            learning_rate=training["learning_rate"],
            seed=training["seed"],
            require_gpu=require_gpu,
            upstream=upstream,
            stacked_splits=stacked_splits,
        )
