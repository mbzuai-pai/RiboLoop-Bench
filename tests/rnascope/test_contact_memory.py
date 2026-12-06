from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from riboloop_bench.rnascope.upstream.contact import memory_efficient_contact_forward


def _contact_map_class(upstream: Path) -> type[Any]:
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from modules.structure_task_contact_map import ContactMap

    return ContactMap


@pytest.mark.upstream
@pytest.mark.parametrize("head", ["MLP", "CNN", "ResNet"])
def test_memory_efficient_contact_forward_matches_released_head_and_gradients(
    head: str, rnascope_upstream: Path
) -> None:
    torch.manual_seed(42)
    contact_map = _contact_map_class(rnascope_upstream)
    reference = contact_map(input_size=4, classifi_type=head, num_labels=2)
    reference.eval()
    efficient = copy.deepcopy(reference)
    inputs = torch.randn(1, 5, 4)

    reference_prediction = reference(inputs)[0]
    efficient_prediction = memory_efficient_contact_forward(efficient, inputs)[0]

    torch.testing.assert_close(efficient_prediction, reference_prediction, rtol=1e-5, atol=1e-6)

    reference_prediction.square().mean().backward()
    efficient_prediction.square().mean().backward()
    efficient_parameters = dict(efficient.named_parameters())
    for name, parameter in reference.named_parameters():
        assert parameter.grad is not None
        assert efficient_parameters[name].grad is not None
        torch.testing.assert_close(efficient_parameters[name].grad, parameter.grad, rtol=2e-4, atol=2e-6)
