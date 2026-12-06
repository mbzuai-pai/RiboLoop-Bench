"""Atomic best/latest checkpoints for corrected RNA-Scope trainers."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import Tensor, nn

from riboloop_bench.common.io import write_atomic
from riboloop_bench.rnascope.runtime import env_flag

_SCHEMA_VERSION = 1


@dataclass
class TrainingState:
    """Resume state captured at the end of a fully evaluated epoch."""

    next_epoch: int
    best_metric: float
    best_epoch: int | None
    early_stopping: int
    validated_epoch: int | None = None
    improved: bool = False


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    def save(temporary: Path) -> None:
        torch.save(payload, temporary)
        # A resumed unit trusts these files, so their bytes must be on disk before the rename.
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())

    write_atomic(destination, save)


def _cpu_model_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().to(device="cpu", copy=True) for name, value in model.state_dict().items()}


def _load_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError("Checkpoint payload must be a mapping")
    return cast(dict[str, Any], payload)


def read_checkpoint_metadata(path: Path, *, checkpoint_id: str) -> dict[str, Any]:
    """Read validated checkpoint metadata without returning tensors."""
    payload = _load_payload(path)
    if payload.get("schema_version") != _SCHEMA_VERSION:
        raise RuntimeError("Unsupported RNA-Scope checkpoint schema")
    if payload.get("checkpoint_id") != checkpoint_id:
        raise RuntimeError("RNA-Scope checkpoint belongs to a different RunSpec")
    return {
        "kind": payload.get("kind"),
        "metric": payload.get("metric"),
        "mode": payload.get("mode"),
        "best_metric": payload.get("best_metric"),
        "best_epoch": payload.get("best_epoch"),
        "completed_epoch": payload.get("completed_epoch"),
    }


class TrainingCheckpoint:
    """Save and restore the trainable RNA-Scope head and AdamW state."""

    def __init__(
        self,
        *,
        directory: Path,
        checkpoint_id: str,
        metric: str,
        mode: Literal["max", "min"],
        accelerator: Any,
    ) -> None:
        self.directory = directory
        self.checkpoint_id = checkpoint_id
        self.metric = metric
        self.mode = mode
        self.accelerator = accelerator
        self.latest_path = directory / "latest.pt"
        self.best_path = directory / "best.pt"

    @classmethod
    def from_environment(cls, accelerator: Any) -> TrainingCheckpoint:
        """Build a manager from runner-owned, attempt-independent settings."""
        directory = os.environ.get("RIBOLOOP_CHECKPOINT_DIR", "").strip()
        checkpoint_id = os.environ.get("RIBOLOOP_CHECKPOINT_ID", "").strip()
        metric = os.environ.get("RIBOLOOP_VALIDATION_METRIC", "").strip()
        mode = os.environ.get("RIBOLOOP_VALIDATION_MODE", "").strip().lower()
        if not directory or not checkpoint_id or not metric:
            raise RuntimeError("Runner did not configure RNA-Scope checkpoint provenance")
        if mode not in {"max", "min"}:
            raise RuntimeError("RIBOLOOP_VALIDATION_MODE must be max or min")
        return cls(
            directory=Path(directory),
            checkpoint_id=checkpoint_id,
            metric=metric,
            mode=cast(Literal["max", "min"], mode),
            accelerator=accelerator,
        )

    def _model(self, model: nn.Module) -> nn.Module:
        unwrapped = self.accelerator.unwrap_model(model)
        if not isinstance(unwrapped, nn.Module):
            raise TypeError("Accelerator did not return an nn.Module")
        return unwrapped

    def _prepare_model_device(self, model: nn.Module) -> nn.Module:
        unwrapped = self._model(model)
        if env_flag("RIBOLOOP_CONTACT_DUAL_GPU"):
            if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
                raise RuntimeError("Dual-GPU contact checkpoints require exactly two visible accelerators")
            unwrapped.to(torch.device("cuda:1"))
        return unwrapped

    def _validate(self, payload: dict[str, Any], *, kind: str) -> None:
        expected = {
            "schema_version": _SCHEMA_VERSION,
            "kind": kind,
            "checkpoint_id": self.checkpoint_id,
            "metric": self.metric,
            "mode": self.mode,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise RuntimeError(f"RNA-Scope {kind} checkpoint mismatch: {key}")

    def _initial_state(self) -> TrainingState:
        initial = float("-inf") if self.mode == "max" else float("inf")
        return TrainingState(next_epoch=0, best_metric=initial, best_epoch=None, early_stopping=0)

    def restore(self, model: nn.Module, optimizer: Any) -> TrainingState:
        """Restore latest head, AdamW, scaler, RNG, and early-stopping state."""
        unwrapped = self._prepare_model_device(model)
        if not self.latest_path.is_file():
            return self._initial_state()

        payload = _load_payload(self.latest_path)
        self._validate(payload, kind="latest")
        model_state = payload.get("model_state_dict")
        optimizer_state = payload.get("optimizer_state_dict")
        state_payload = payload.get("training_state")
        if (
            not isinstance(model_state, dict)
            or not isinstance(optimizer_state, dict)
            or not isinstance(state_payload, dict)
        ):
            raise RuntimeError("RNA-Scope latest checkpoint is incomplete")
        unwrapped.load_state_dict(model_state, strict=True)
        optimizer.load_state_dict(optimizer_state)

        scaler = getattr(self.accelerator, "scaler", None)
        scaler_state = payload.get("scaler_state_dict")
        if scaler is not None and isinstance(scaler_state, dict):
            scaler.load_state_dict(scaler_state)

        rng = payload.get("rng_state")
        if isinstance(rng, dict):
            python_state = rng.get("python")
            numpy_state = rng.get("numpy")
            torch_state = rng.get("torch")
            cuda_state = rng.get("cuda")
            if python_state is not None:
                random.setstate(python_state)
            if numpy_state is not None:
                np.random.set_state(numpy_state)
            if isinstance(torch_state, Tensor):
                torch.set_rng_state(torch_state)
            if torch.cuda.is_available() and isinstance(cuda_state, list):
                torch.cuda.set_rng_state_all(cuda_state)

        state = TrainingState(
            next_epoch=int(state_payload["next_epoch"]),
            best_metric=float(state_payload["best_metric"]),
            best_epoch=None if state_payload.get("best_epoch") is None else int(state_payload["best_epoch"]),
            early_stopping=int(state_payload["early_stopping"]),
        )
        self._repair_best_from_latest(payload, state)
        return state

    def _repair_best_from_latest(self, latest: dict[str, Any], state: TrainingState) -> None:
        if state.best_epoch is None or state.best_epoch != latest.get("completed_epoch"):
            return
        if self.best_path.is_file():
            best = read_checkpoint_metadata(self.best_path, checkpoint_id=self.checkpoint_id)
            if best.get("best_epoch") == state.best_epoch and best.get("best_metric") == state.best_metric:
                return
        model_state = latest.get("model_state_dict")
        if not isinstance(model_state, dict):
            raise RuntimeError("Cannot repair best checkpoint from incomplete latest checkpoint")
        _atomic_torch_save(self._best_payload(model_state, state), self.best_path)

    def record_validation(self, state: TrainingState, *, epoch: int, metric: float) -> None:
        """Update strict early stopping from one completed validation pass."""
        if epoch != state.next_epoch:
            raise RuntimeError(f"Expected validation epoch {state.next_epoch}, received {epoch}")
        value = float(metric)
        improved = value > state.best_metric if self.mode == "max" else value < state.best_metric
        state.validated_epoch = epoch
        state.improved = improved
        if improved:
            state.best_metric = value
            state.best_epoch = epoch
            state.early_stopping = 0
        else:
            state.early_stopping += 1

    def _common_payload(self, *, kind: str, state: TrainingState, completed_epoch: int) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "kind": kind,
            "checkpoint_id": self.checkpoint_id,
            "metric": self.metric,
            "mode": self.mode,
            "best_metric": state.best_metric,
            "best_epoch": state.best_epoch,
            "completed_epoch": completed_epoch,
        }

    def _best_payload(self, model_state: dict[str, Tensor], state: TrainingState) -> dict[str, Any]:
        if state.best_epoch is None:
            raise RuntimeError("Cannot save best checkpoint before validation")
        return {
            **self._common_payload(kind="best", state=state, completed_epoch=state.best_epoch),
            "model_state_dict": model_state,
        }

    def save_epoch(self, *, epoch: int, model: nn.Module, optimizer: Any, state: TrainingState) -> None:
        """Atomically save a fully trained, validated, and tested epoch."""
        if state.validated_epoch != epoch:
            raise RuntimeError("Cannot checkpoint an epoch before its validation completes")
        unwrapped = self._model(model)
        model_state = _cpu_model_state(unwrapped)
        state.next_epoch = epoch + 1
        state_payload = asdict(state)
        state_payload["validated_epoch"] = None
        state_payload["improved"] = False
        scaler = getattr(self.accelerator, "scaler", None)
        latest = {
            **self._common_payload(kind="latest", state=state, completed_epoch=epoch),
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "training_state": state_payload,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
        }
        _atomic_torch_save(latest, self.latest_path)
        if state.improved:
            _atomic_torch_save(self._best_payload(model_state, state), self.best_path)
        state.validated_epoch = None
        state.improved = False
