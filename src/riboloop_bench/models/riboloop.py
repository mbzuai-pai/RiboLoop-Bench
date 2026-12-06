"""RiboLoop-only extras: hooks on every executed block (Alpha's shared block, or Beta's Prelude, Core and Coda)."""

from __future__ import annotations

from typing import Any

import torch


def capture_blocks(adapter: Any, captures: list[torch.Tensor]) -> list[Any]:
    """Append every executed RiboLoop block output; shared weights are captured once per loop."""
    backbone = adapter.model.riboloop
    blocks = [backbone.block] if hasattr(backbone, "block") else [*backbone.prelude, *backbone.core, *backbone.coda]

    def capture(module: Any, inputs: Any, result: torch.Tensor) -> None:
        del module, inputs
        captures.append(result.detach().float().cpu())

    return [block.register_forward_hook(capture) for block in blocks]
