from __future__ import annotations

from types import SimpleNamespace

import pytest

from riboloop_bench.rnascope.runtime import validate_accelerator


def _fake_torch(*, hip: str | None, available: bool, devices: int) -> SimpleNamespace:
    return SimpleNamespace(
        __version__="2.7.1+test",
        version=SimpleNamespace(hip=hip),
        cuda=SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: devices,
        ),
    )


def test_accepts_rocm_single_gpu_worker() -> None:
    result = validate_accelerator(
        require_rocm=True,
        require_single_gpu=True,
        torch_module=_fake_torch(hip="7.2", available=True, devices=1),
    )
    assert result["hip_version"] == "7.2"
    assert result["visible_devices"] == 1


def test_rejects_non_rocm_torch() -> None:
    with pytest.raises(RuntimeError, match="ROCm PyTorch"):
        validate_accelerator(
            require_rocm=True,
            torch_module=_fake_torch(hip=None, available=True, devices=1),
        )


def test_rejects_worker_that_sees_all_eight_gpus() -> None:
    with pytest.raises(RuntimeError, match="exactly one accelerator"):
        validate_accelerator(
            require_single_gpu=True,
            torch_module=_fake_torch(hip="7.2", available=True, devices=8),
        )


def test_accepts_explicit_dual_gpu_worker() -> None:
    result = validate_accelerator(
        require_rocm=True,
        require_single_gpu=False,
        expected_gpu_count=2,
        torch_module=_fake_torch(hip="7.2", available=True, devices=2),
    )
    assert result["visible_devices"] == 2


def test_rejects_wrong_explicit_gpu_count() -> None:
    with pytest.raises(RuntimeError, match="exactly 2 visible accelerators"):
        validate_accelerator(
            expected_gpu_count=2,
            torch_module=_fake_torch(hip="7.2", available=True, devices=1),
        )
