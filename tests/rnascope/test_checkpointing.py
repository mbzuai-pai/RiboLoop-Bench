from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from riboloop_bench.rnascope.checkpointing import TrainingCheckpoint, read_checkpoint_metadata


class FakeAccelerator:
    scaler = None

    def unwrap_model(self, model: nn.Module) -> nn.Module:
        return model


def _manager(tmp_path: Path, *, mode: str = "max") -> TrainingCheckpoint:
    assert mode in {"max", "min"}
    return TrainingCheckpoint(
        directory=tmp_path,
        checkpoint_id="run-config-hash",
        metric="f1",
        mode=mode,  # type: ignore[arg-type]
        accelerator=FakeAccelerator(),
    )


def _train_step(model: nn.Module, optimizer: Any, value: float) -> None:
    optimizer.zero_grad()
    loss = model(torch.tensor([[value]])).square().mean()
    loss.backward()
    optimizer.step()


def test_best_and_latest_checkpoints_restore_model_adamw_and_training_state(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    manager = _manager(tmp_path)
    state = manager.restore(model, optimizer)

    _train_step(model, optimizer, 1.0)
    manager.record_validation(state, epoch=0, metric=0.8)
    best_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    manager.save_epoch(epoch=0, model=model, optimizer=optimizer, state=state)

    _train_step(model, optimizer, 2.0)
    manager.record_validation(state, epoch=1, metric=0.7)
    latest_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    manager.save_epoch(epoch=1, model=model, optimizer=optimizer, state=state)

    restored_model = nn.Linear(1, 1)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.1)
    restored = manager.restore(restored_model, restored_optimizer)

    assert restored.next_epoch == 2
    assert restored.best_epoch == 0
    assert restored.best_metric == pytest.approx(0.8)
    assert restored.early_stopping == 1
    assert restored_optimizer.state_dict()["state"]
    for name, value in restored_model.state_dict().items():
        torch.testing.assert_close(value, latest_weights[name])

    best_payload = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)
    for name, value in best_payload["model_state_dict"].items():
        torch.testing.assert_close(value, best_weights[name])
    assert read_checkpoint_metadata(tmp_path / "best.pt", checkpoint_id="run-config-hash") == {
        "kind": "best",
        "metric": "f1",
        "mode": "max",
        "best_metric": pytest.approx(0.8),
        "best_epoch": 0,
        "completed_epoch": 0,
    }


def test_latest_can_repair_an_interrupted_best_write(tmp_path: Path) -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    manager = _manager(tmp_path, mode="min")
    state = manager.restore(model, optimizer)
    manager.record_validation(state, epoch=0, metric=0.4)
    manager.save_epoch(epoch=0, model=model, optimizer=optimizer, state=state)
    manager.best_path.unlink()

    restored_model = nn.Linear(1, 1)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.1)
    restored = manager.restore(restored_model, restored_optimizer)

    assert restored.best_epoch == 0
    assert manager.best_path.is_file()
    metadata = read_checkpoint_metadata(manager.best_path, checkpoint_id="run-config-hash")
    assert metadata["mode"] == "min"
    assert metadata["best_metric"] == pytest.approx(0.4)


def test_checkpoint_rejects_out_of_order_validation(tmp_path: Path) -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    manager = _manager(tmp_path)
    state = manager.restore(model, optimizer)
    with pytest.raises(RuntimeError, match="Expected validation epoch 0"):
        manager.record_validation(state, epoch=1, metric=0.5)
