"""Memory-equivalent contact-map execution for wide frozen embeddings."""

from __future__ import annotations

import importlib
from typing import Any, cast

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from riboloop_bench.rnascope.runtime import env_flag


def _pairwise_affine(inputs: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """Apply an affine map to ``concat(x_i, x_j)`` without building the concat."""
    hidden = inputs.shape[-1]
    if weight.shape[1] != hidden * 2:
        raise RuntimeError("Contact-map pairwise linear input does not match the embedding width")
    left_weight, right_weight = torch.split(weight, hidden, dim=1)
    left = functional.linear(inputs, left_weight)
    right = functional.linear(inputs, right_weight)
    result = left.unsqueeze(2) + right.unsqueeze(1)
    if bias is not None:
        result = result + bias
    return result


def _pairwise_linear(inputs: Tensor, layer: nn.Linear) -> Tensor:
    return _pairwise_affine(inputs, layer.weight, layer.bias)


def _valid_axis_mask(length: int, *, kernel_index: int, padding: int, dilation: int, device: torch.device) -> Tensor:
    positions = torch.arange(length, device=device)
    source = positions - padding + kernel_index * dilation
    return source.ge(0).logical_and(source.lt(length))


def _pairwise_first_conv(inputs: Tensor, layer: nn.Conv2d) -> Tensor:
    """Apply the first pairwise 2-D convolution without materializing 2H channels."""
    if layer.groups != 1 or layer.stride != (1, 1):
        raise RuntimeError("Memory-efficient contact CNN requires an ungrouped stride-one first convolution")
    hidden = inputs.shape[-1]
    if layer.in_channels != hidden * 2:
        raise RuntimeError("Contact-map first convolution does not match the embedding width")

    left_weight, right_weight = torch.split(layer.weight, hidden, dim=1)
    batch, length, _ = inputs.shape
    output = inputs.new_zeros((batch, layer.out_channels, length, length))
    sequence = inputs.transpose(1, 2)
    kernel_height, kernel_width = cast(tuple[int, int], layer.kernel_size)
    padding_height, padding_width = cast(tuple[int, int], layer.padding)
    dilation_height, dilation_width = cast(tuple[int, int], layer.dilation)

    for kernel_column in range(kernel_width):
        projected = functional.conv1d(
            sequence,
            left_weight[:, :, :, kernel_column],
            padding=padding_height,
            dilation=dilation_height,
        )
        column_mask = _valid_axis_mask(
            length,
            kernel_index=kernel_column,
            padding=padding_width,
            dilation=dilation_width,
            device=inputs.device,
        )
        output = output + projected.unsqueeze(-1) * column_mask.view(1, 1, 1, length)

    for kernel_row in range(kernel_height):
        projected = functional.conv1d(
            sequence,
            right_weight[:, :, kernel_row, :],
            padding=padding_width,
            dilation=dilation_width,
        )
        row_mask = _valid_axis_mask(
            length,
            kernel_index=kernel_row,
            padding=padding_height,
            dilation=dilation_height,
            device=inputs.device,
        )
        output = output + projected.unsqueeze(-2) * row_mask.view(1, 1, length, 1)

    if layer.bias is not None:
        output = output + layer.bias.view(1, -1, 1, 1)
    return output


def _predict_pairwise(inputs: Tensor, head: Any) -> Tensor:
    name = type(head).__name__
    if name == "ClassificationHead_MLP":
        hidden = functional.relu(_pairwise_linear(inputs, cast(nn.Linear, head.dense)))
        return cast(Tensor, head.linear(hidden))
    if name == "ClassificationHead_CNN":
        hidden = functional.relu(_pairwise_first_conv(inputs, cast(nn.Conv2d, head.conv1)))
        hidden = functional.relu(head.conv2(hidden))
        hidden = hidden.permute(0, 2, 3, 1).squeeze(2)
        return cast(Tensor, head.output(hidden))
    if name == "ClassificationHead_ResNet":
        first_layer = head.proj._modules["first_layer"][0]
        if not isinstance(first_layer, nn.Conv2d) or first_layer.kernel_size != (1, 1):
            raise RuntimeError("Memory-efficient contact ResNet requires its released 1x1 projection")
        projected = _pairwise_affine(inputs, first_layer.weight.flatten(1), first_layer.bias).permute(0, 3, 1, 2)
        hidden = head.proj._modules["resnet"](projected)
        hidden = hidden.permute(0, 2, 3, 1).squeeze(2)
        return cast(Tensor, head.output(hidden))
    if name == "ClassificationHead_LinearProbing":
        return _pairwise_linear(inputs, cast(nn.Linear, head.linear))
    raise RuntimeError(f"Unsupported RNA-Scope contact-map head: {name}")


def memory_efficient_contact_forward(
    self: Any,
    inputs: Tensor,
    sequence_length: Tensor | None = None,
    targets: Tensor | None = None,
    remove_start_stop: bool = False,
    remove_stop: bool = False,
    remove_start: bool = False,
    attention_mask: Tensor | None = None,
    return_metric: bool = False,
) -> tuple[Any, ...]:
    """Run the released contact head without allocating ``[B,L,L,2H]``."""
    if env_flag("RIBOLOOP_CONTACT_DUAL_GPU"):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
            raise RuntimeError("Dual-GPU contact execution requires exactly two visible accelerators")
        head_device = torch.device("cuda:1")
        first_parameter = next(self.parameters())
        if first_parameter.device != head_device:
            self.to(head_device)
        inputs = inputs.to(head_device, non_blocking=True)
        if sequence_length is not None:
            sequence_length = sequence_length.to(head_device, non_blocking=True)
        if targets is not None:
            targets = targets.to(head_device, non_blocking=True)
        if attention_mask is not None:
            attention_mask = attention_mask.to(head_device, non_blocking=True)

    if self.convert_dense:
        inputs = self.embed_tokens(inputs)
    if remove_start_stop:
        inputs = inputs[:, 1:-1, :]
        if attention_mask is not None:
            attention_mask = attention_mask[:, 1:-1]
            inputs = inputs * attention_mask.unsqueeze(-1)
    if remove_stop:
        inputs = inputs[:, :-1, :]
        if attention_mask is not None:
            attention_mask = attention_mask[:, :-1]
            inputs = inputs * attention_mask.unsqueeze(-1)
    if remove_start:
        inputs = inputs[:, 1:, :]
        if attention_mask is not None:
            attention_mask = attention_mask[:, 1:]
            inputs = inputs * attention_mask.unsqueeze(-1)

    def predict(values: Tensor) -> Tensor:
        return _predict_pairwise(values, self.predict_head)

    prediction = checkpoint(predict, inputs, use_reentrant=False) if torch.is_grad_enabled() else predict(inputs)
    prediction = (prediction + prediction.transpose(1, 2)) / 2
    outputs: tuple[Any, ...] = (prediction,)
    if targets is None:
        return outputs

    loss = self.criterion(prediction.view(-1, 2), targets.view(-1))
    if not return_metric:
        return prediction, loss
    if sequence_length is None:
        raise ValueError("Contact-map metrics require sequence lengths")
    short_range = self.compute_precision_at_short_range(sequence_length, prediction, targets)
    long_range = self.compute_precision_at_long_range(sequence_length, prediction, targets)
    metrics = {
        "short_l": short_range[0],
        "short_l2": short_range[1],
        "short_l5": short_range[2],
        "short_l10": short_range[3],
        "long_l": long_range[0],
        "long_l2": long_range[1],
        "long_l5": long_range[2],
        "long_l10": long_range[3],
    }
    return prediction, loss, metrics


def install_memory_efficient_contact_map() -> None:
    """Install the equivalent forward method on the process-local upstream class."""
    module = importlib.import_module("modules.structure_task_contact_map")
    contact_map = module.ContactMap
    if getattr(contact_map.forward, "_riboloop_memory_efficient", False):
        return
    memory_efficient_contact_forward._riboloop_memory_efficient = True  # type: ignore[attr-defined]
    contact_map.forward = memory_efficient_contact_forward
