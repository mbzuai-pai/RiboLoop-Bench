"""Fail-fast accelerator checks for RNA-Scope GPU workers."""

from __future__ import annotations

import os
from typing import Any


def env_flag(name: str) -> bool:
    """Whether an environment flag such as ``RIBOLOOP_REQUIRE_ROCM`` is set to 1, true, yes or on."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def validate_accelerator(
    *,
    require_rocm: bool | None = None,
    require_single_gpu: bool | None = None,
    expected_gpu_count: int | None = None,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Validate the worker's PyTorch build and visible accelerator count.

    Each check defaults to an opt-in environment flag (``RIBOLOOP_REQUIRE_ROCM``,
    ``RIBOLOOP_REQUIRE_SINGLE_GPU``, ``RIBOLOOP_EXPECTED_GPU_COUNT``), so local CPU development works;
    cluster workers set them before starting a unit.
    """
    if torch_module is None:
        import torch

        torch_module = torch
    runtime: Any = torch_module

    if require_rocm is None:
        require_rocm = env_flag("RIBOLOOP_REQUIRE_ROCM")
    if require_single_gpu is None:
        require_single_gpu = env_flag("RIBOLOOP_REQUIRE_SINGLE_GPU")
    if expected_gpu_count is None:
        raw_expected = os.environ.get("RIBOLOOP_EXPECTED_GPU_COUNT", "").strip()
        expected_gpu_count = int(raw_expected) if raw_expected else None
    if expected_gpu_count is not None and expected_gpu_count <= 0:
        raise ValueError("RIBOLOOP_EXPECTED_GPU_COUNT must be positive")

    hip_version = getattr(runtime.version, "hip", None)
    cuda = runtime.cuda
    accelerator_available = bool(cuda.is_available())
    visible_devices = int(cuda.device_count())

    if require_rocm and not hip_version:
        raise RuntimeError(
            "ROCm PyTorch is required, but torch.version.hip is empty; "
            "another PyTorch build may have replaced the ROCm build in this environment"
        )
    if require_single_gpu and (not accelerator_available or visible_devices != 1):
        raise RuntimeError(
            "Each worker must see exactly one accelerator; "
            f"available={accelerator_available}, visible_devices={visible_devices}"
        )
    if expected_gpu_count is not None and (not accelerator_available or visible_devices != expected_gpu_count):
        raise RuntimeError(
            f"Worker requires exactly {expected_gpu_count} visible accelerators; "
            f"available={accelerator_available}, visible_devices={visible_devices}"
        )

    return {
        "torch_version": str(runtime.__version__),
        "hip_version": None if hip_version is None else str(hip_version),
        "accelerator_available": accelerator_available,
        "visible_devices": visible_devices,
    }
