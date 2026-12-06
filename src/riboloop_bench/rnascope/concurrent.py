"""Run independent units on allocated GPUs, filling a slot as soon as it is free."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def rnascope_command(name: str, *arguments: object) -> list[str]:
    """``python -u -m riboloop_bench rnascope <name> <arguments>``, to run as a child process."""
    return [sys.executable, "-u", "-m", "riboloop_bench", "rnascope", name, *map(str, arguments)]


def visible_devices() -> list[str]:
    """The GPUs named by ``CUDA_VISIBLE_DEVICES``; a pool shares exactly these."""
    devices = [device for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if device]
    if not devices:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the GPUs this pool may use")
    return devices


def run_commands(
    commands: list[list[str]],
    devices: list[str],
    per_gpu: int,
    logs: Path,
    threads: int = 1,
    followups: dict[int, list[list[str]]] | None = None,
) -> None:
    """Each child gets one visible GPU, its own log, and bounded CPU threads.

    Commands must use independent output directories. A failure is retained and
    reported after other units finish; failed units are never silently retried.
    Optional dependent commands enter the same queue only after their parent
    succeeds, allowing cached heads to start as soon as a model cache is ready.
    """
    if not devices or min(per_gpu, threads) < 1:
        raise ValueError("At least one GPU, slot and CPU thread are required")
    logs.mkdir(parents=True, exist_ok=True)
    all_commands = list(commands)
    children = {}
    for parent, units in (followups or {}).items():
        children[parent] = list(range(len(all_commands), len(all_commands) + len(units)))
        all_commands.extend(units)
    pending: queue.Queue[tuple[int, list[str]] | None] = queue.Queue()
    for item in enumerate(commands):
        pending.put(item)

    def worker(device: str) -> list[int]:
        failed: list[int] = []
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[name] = str(threads)
        # These are independent single-process trainers, not distributed ranks.
        for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
            env.pop(name, None)
        while True:
            item = pending.get()
            if item is None:
                pending.task_done()
                return failed
            index, command = item
            started = time.monotonic()
            print(f"UNIT_START index={index} gpu={device}", flush=True)
            with (logs / f"unit-{index}.log").open("a") as handle:
                try:
                    result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
                    returncode = result.returncode
                except OSError as error:
                    handle.write(f"Could not start unit: {error}\n")
                    returncode = 127
            print(
                f"UNIT_END index={index} gpu={device} exit={returncode} seconds={time.monotonic() - started:.2f}",
                flush=True,
            )
            if returncode:
                failed.append(index)
            else:
                for child in children.get(index, []):
                    pending.put((child, all_commands[child]))
            pending.task_done()

    with ThreadPoolExecutor(max_workers=len(devices) * per_gpu) as pool:
        futures = [pool.submit(worker, device) for _ in range(per_gpu) for device in devices]
        pending.join()
        for _ in futures:
            pending.put(None)
        failed = [index for future in futures for index in future.result()]
    if failed:
        raise RuntimeError(f"Failed units: {sorted(failed)}; see {logs}")
