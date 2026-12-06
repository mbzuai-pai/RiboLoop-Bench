"""Run the released RNA-Scope trainers from validated pooled (MLP) or token (MLP, CNN, ResNet) caches."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from riboloop_bench.common.io import write_csv
from riboloop_bench.models.base import require_single_gpu
from riboloop_bench.rnascope.checkpointing import read_checkpoint_metadata
from riboloop_bench.rnascope.concurrent import rnascope_command, run_commands, visible_devices
from riboloop_bench.rnascope.metrics import prediction_metrics, prediction_name, recompute_metrics, targets
from riboloop_bench.rnascope.models.pooled import PooledAdapter
from riboloop_bench.rnascope.pooled import find_cache
from riboloop_bench.rnascope.protocol import validation_objective
from riboloop_bench.rnascope.results.parser import metrics_for_epoch, parse_upstream_log
from riboloop_bench.rnascope.tasks import EPOCHS, LOG_SPECIES, TASKS, TRAINERS, evaluation_groups, sequence_text
from riboloop_bench.rnascope.tokens import TokenCacheAdapter
from riboloop_bench.rnascope.upstream.bridge import (
    RIBOLOOP_MODEL_NAME,
    install_bridge,
    load_head,
    load_training_function,
)


def check_logged_value(
    records: list[dict[str, Any]], split: str, subset: str | None, metric: str, value: float
) -> None:
    """Match human cohort names to the existing parser and retain its four-decimal tolerance."""
    logged_subset = subset.replace(" ", "_") if subset else None
    matches = [r for r in records if r["split"] == split and r["subset"] == logged_subset and r["metric"] == metric]
    if len(matches) != 1 or abs(matches[0]["value"] - value) > 5.1e-5:
        raise ValueError(f"Best-epoch log mismatch: {split}/{subset}/{metric}: {matches} vs {value}")


def evaluate_best(
    output: Path,
    adapter: PooledAdapter | TokenCacheAdapter,
    rows: list[dict[str, Any]],
    kind: str,
    labels: int,
    upstream: Path,
    checkpoint_id: str,
    head_name: str = "MLP",
) -> tuple[int, list[dict[str, Any]]]:
    """Re-evaluate best.pt and compare with its original validation/test log records."""
    # A completed run skips the trainer that would otherwise move the adapter to CUDA.
    adapter.cuda()
    best_path = output / "checkpoints/best.pt"
    metadata = read_checkpoint_metadata(best_path, checkpoint_id=checkpoint_id)
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    weights = payload["model_state_dict"]
    if not all(key.startswith("predict_head.") and torch.isfinite(value).all() for key, value in weights.items()):
        raise ValueError("Unexpected or non-finite MLP checkpoint")
    head = load_head(upstream, head_name)(adapter.hidden_size, level="Sequence", num_labels=labels).cuda().eval()
    head.load_state_dict({key.removeprefix("predict_head."): value for key, value in weights.items()}, strict=True)
    epoch = int(metadata["best_epoch"])
    recorded = metrics_for_epoch(parse_upstream_log((output / "training.log").read_text()), epoch)
    result: list[dict[str, Any]] = []
    for split, subset, indices in evaluation_groups(rows, kind):
        predictions = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for start in range(0, len(indices), 12):
                batch = indices[start : start + 12]
                sequences = [sequence_text(rows[i], adapter.max_nucleotide_length) for i in batch]
                ids, mask = adapter.tokenize_batch(sequences, adapter.max_nucleotide_length)
                mask = mask.cuda()
                features = adapter(ids.cuda(), attention_mask=mask)
                logits = head(features, mask)
                predictions.append(logits.float().cpu().numpy())
        logits = np.concatenate(predictions)
        # The released multilabel wrapper applies sigmoid in the forward autocast dtype.
        if kind == "multilabel":
            probability = torch.sigmoid(torch.from_numpy(logits).cuda().half())
            logits = (probability > 0.5).float().cpu().numpy()
        truth = targets(rows, indices, kind)
        values = prediction_metrics(kind, truth, logits)
        if not all(np.isfinite(list(values.values()))) or not np.isfinite(logits).all():
            raise ValueError("Non-finite final predictions or metrics")
        source = "supplement" if subset == "Shkumatava" else "released"
        if source == "released":
            for metric, value in values.items():
                check_logged_value(
                    recorded, split, LOG_SPECIES.get(kind, {}).get(subset, subset) if subset else None, metric, value
                )
        if split == "validation" and abs(values[str(metadata["metric"])] - metadata["best_metric"]) > 1e-7:
            raise ValueError("Best-checkpoint validation objective does not reproduce")
        np.savez_compressed(
            output / f"{prediction_name(split, subset)}.npz", indices=np.array(indices), prediction=logits, target=truth
        )
        result.extend(
            {"split": split, "subset": subset or "", "metric": key, "value": value, "n": len(indices), "source": source}
            for key, value in values.items()
        )
    return epoch, result


def run_cached(
    cache_path: Path,
    data_root: Path,
    upstream: Path,
    output: Path,
    model: str,
    task_index: int,
    seed: int = 42,
    epochs: int = EPOCHS,
    head_name: str = "MLP",
) -> None:
    """Keep the original loaders, losses, trainer, optimizer, early stopping and checkpoints."""
    require_single_gpu()
    relative, kind, labels = TASKS[task_index]
    config_name, function_name = TRAINERS[task_index]
    rows = json.loads((data_root / relative).read_text())
    adapter: PooledAdapter | TokenCacheAdapter
    with h5py.File(cache_path, "r") as cache:
        if cache.attrs["model"] != model:
            raise ValueError("Cache belongs to another model")
        maximum = int(cache.attrs["max_length"])
        k = int(cache.attrs["k"])
        if "states" in cache:
            if cache.attrs["task"] != relative:
                raise ValueError("Token cache belongs to another task")
            sequences = [sequence_text(row, maximum) for row in rows]
            adapter = TokenCacheAdapter(cache_path, sequences, model, maximum)
        else:
            if head_name != "MLP":
                raise ValueError("CNN/ResNet require per-nucleotide states, not pooled vectors")
            group = cache[relative.removesuffix(".json")]
            sequences = group["sequence"].asstr()[:].tolist()
            if sequences != [sequence_text(row, maximum) for row in rows]:
                raise ValueError("Cache/source sequence alignment differs")
            adapter = PooledAdapter(sequences, torch.from_numpy(group["pooled"][:]), maximum)
    output.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.load(upstream / "configs" / f"{config_name}.yaml")
    config.seed = seed
    config.training.epochs = epochs
    config.task.data_path = str((data_root / relative).resolve())
    config.task.module_type = head_name
    config.task.num_labels = labels
    config.model.model_name = RIBOLOOP_MODEL_NAME  # The bridge's dispatch key, not the result's model name.
    config.model.embedding_size = adapter.hidden_size
    config.model.max_length = maximum
    config.model.remove_start_stop = config.model.remove_start = config.model.remove_stop = False
    config.model.convert_dense = False
    config.logging.wandb = False
    config.source_model = model
    config.cached_inference_k = k
    settings_path = output / "config.yaml"
    if settings_path.exists() and OmegaConf.load(settings_path) != config:
        raise ValueError("Output directory has a different configuration")
    OmegaConf.save(config, settings_path)
    checkpoint_id = f"{model}/{Path(relative).stem}/s{seed}"
    if head_name != "MLP":
        checkpoint_id += f"/{head_name}"
    objective = validation_objective(function_name)
    os.environ.update(
        {
            "RIBOLOOP_CHECKPOINT_DIR": str(output / "checkpoints"),
            "RIBOLOOP_CHECKPOINT_ID": checkpoint_id,
            "RIBOLOOP_VALIDATION_METRIC": objective.metric,
            "RIBOLOOP_VALIDATION_MODE": objective.mode,
        }
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        force=True,
        handlers=[logging.FileHandler(output / "training.log"), logging.StreamHandler()],
    )
    previous = Path.cwd()
    try:
        os.chdir(upstream)
        install_bridge(upstream, adapter)
        training = load_training_function(upstream, function_name)
        logging.info("CACHE_TRAIN model=%s task=%s seed=%s context=%s", model, relative, seed, maximum)
        if not (output / "results.csv").is_file():
            training(config)
        epoch, result = evaluate_best(output, adapter, rows, kind, labels, upstream, checkpoint_id, head_name)
        for row in result:
            row.update(model=model, task=Path(relative).stem, seed=seed, best_epoch=epoch, max_length=maximum)
            if head_name != "MLP":
                row["head"] = head_name
        write_csv(output / "results.csv", result)
        logging.info("CACHED_RUN_PASS model=%s task=%s best_epoch=%s", model, relative, epoch)
    finally:
        os.chdir(previous)
        if isinstance(adapter, TokenCacheAdapter):
            adapter.close()


def run_cached_pool(
    *,
    cache_roots: list[Path],
    data_root: Path,
    upstream: Path,
    run_root: Path,
    models: list[str],
    task_indices: list[int],
    per_gpu: int = 4,
    threads: int = 1,
    epochs: int = EPOCHS,
    seed: int = 42,
) -> None:
    """Run every model x task unit with :func:`run_cached`, several per allocated GPU.

    Units whose ``<run-dir>/outputs/<model>/task-<index>/results.csv`` exists are skipped.
    """
    commands = []
    for model in models:
        for task in task_indices:
            output = run_root / "outputs" / model / f"task-{task}"
            if (output / "results.csv").is_file():
                continue
            cache = find_cache(cache_roots, model, task)
            commands.append(
                rnascope_command(
                    "run-cached",
                    *("--cache", cache, "--data-dir", data_root, "--upstream", upstream, "--output-dir", output),
                    *("--model", model, "--task-index", task, "--seed", seed, "--epochs", epochs),
                )
            )
    run_commands(commands, visible_devices(), per_gpu, run_root / "worker-logs", threads)


def aggregate_cached(
    *,
    run_root: Path,
    data_root: Path,
    models: list[str],
    task_indices: list[int],
    seed: int = 42,
    head: str = "MLP",
    epochs: int = EPOCHS,
) -> Path:
    """Verify every unit of a :func:`run_cached_pool` matrix and write ``<run-dir>/summary/metrics.csv``.

    Each unit must have used ``epochs``, ``seed`` and ``head``, reached its stopping condition and kept
    finite weights; every metric in its ``results.csv`` is recomputed from the saved predictions.
    """
    frames = []
    for model in models:
        for task in task_indices:
            relative = TASKS[task][0]
            path = run_root / "outputs" / model / f"task-{task}"
            config = OmegaConf.load(path / "config.yaml")
            if config.seed != seed or config.training.epochs != epochs or config.source_model != model:
                raise ValueError(f"Wrong formal configuration: {path}")
            if config.task.module_type != head:
                raise ValueError(f"Wrong head: {path}")
            latest = torch.load(path / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
            state = latest["training_state"]
            if state["next_epoch"] < epochs and state["early_stopping"] <= 10:
                raise ValueError(f"Training did not reach its stopping condition: {path}")
            best = torch.load(path / "checkpoints/best.pt", map_location="cpu", weights_only=False)
            if not all(torch.isfinite(value).all() for value in best["model_state_dict"].values()):
                raise ValueError(f"Non-finite head: {path}")
            rows = json.loads((data_root / relative).read_text())
            result = pd.read_csv(path / "results.csv", keep_default_na=False)
            if head != "MLP" and not (result["head"] == head).all():
                raise ValueError(f"Wrong result head: {path}")
            if not (result.model == model).all() or not (result.seed == seed).all():
                raise ValueError(f"Wrong result identity: {path}")
            if not (result.best_epoch == best["best_epoch"]).all():
                raise ValueError(f"Wrong best epoch: {path}")
            expected = recompute_metrics(path, rows, task, splits=("validation", "test"))
            for (split, subset, metric), value in expected.items():
                selected = result[(result.split == split) & (result.subset == subset) & (result.metric == metric)]
                if len(selected) != 1 or abs(float(selected.iloc[0].value) - value) > 1e-12:
                    raise ValueError(f"Recomputed metric differs: {path}/{split}/{subset}/{metric}")
            if len(result) != len(expected):
                raise ValueError(f"Unexpected result rows: {path}")
            frames.append(result)
        print(f"CACHED_MODEL_VERIFIED {model}", flush=True)
    output = run_root / "summary" / "metrics.csv"
    output.parent.mkdir(exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)
    print(f"CACHED_MATRIX_VERIFIED models={len(models)} tasks={len(frames)}", flush=True)
    return output
