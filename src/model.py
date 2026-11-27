"""Pretrained VGG16 loading, freezing, and layer-name handling."""
from __future__ import annotations

from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torchvision

from .utils import UserError

# Friendly names -> index inside ``model.features`` (VGG16 convolutional layers).
VGG16_CONV_LAYERS: Dict[str, int] = {
    "conv1_1": 0, "conv1_2": 2,
    "conv2_1": 5, "conv2_2": 7,
    "conv3_1": 10, "conv3_2": 12, "conv3_3": 14,
    "conv4_1": 17, "conv4_2": 19, "conv4_3": 21,
    "conv5_1": 24, "conv5_2": 26, "conv5_3": 28,
}
_INDEX_TO_NAME = {v: k for k, v in VGG16_CONV_LAYERS.items()}


def load_vgg16(device: torch.device, pretrained: bool = True) -> nn.Module:
    """Load VGG16 (ImageNet weights), switch to eval mode and FREEZE all weights.

    Parameters are frozen because Deep Dream never trains the network:
    the *image* is the only thing that gets optimised. ``requires_grad=False``
    also saves memory because no weight gradients are stored.

    ``pretrained=False`` gives random weights; it is only meant for quick
    smoke tests without a download.
    """
    try:
        if pretrained:
            weights = torchvision.models.VGG16_Weights.DEFAULT
            model = torchvision.models.vgg16(weights=weights)
        else:
            model = torchvision.models.vgg16(weights=None)
    except Exception as exc:  # network / cache problems
        raise UserError(
            "Could not load the pretrained VGG16 weights "
            f"({type(exc).__name__}: {exc}).\n"
            "Check your internet connection (the weights, ~528 MB, are downloaded "
            "once and cached by torchvision)."
        ) from exc

    # In-place ReLUs would overwrite the conv outputs we want to capture.
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model.to(device)


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def describe_layers(model: nn.Module) -> List[Tuple[int, str, str]]:
    """List ``(index, layer type, details)`` for every layer in ``model.features``."""
    rows = []
    for idx, layer in enumerate(model.features):
        details = ""
        if isinstance(layer, nn.Conv2d):
            details = f"{layer.in_channels} -> {layer.out_channels} channels"
            if idx in _INDEX_TO_NAME:
                details += f"  [{_INDEX_TO_NAME[idx]}]"
        rows.append((idx, type(layer).__name__, details))
    return rows


def print_layer_table(model: nn.Module) -> None:
    for idx, kind, details in describe_layers(model):
        print(f"{idx:>2} -> {kind:<10} {details}")


def available_layers_text() -> str:
    names = ", ".join(f"{n} (features.{i})" for n, i in VGG16_CONV_LAYERS.items())
    return f"Available convolutional layers: {names}"


def resolve_layer(model: nn.Module, layer: Union[str, int]) -> Tuple[int, str]:
    """Convert ``'conv3_3'``, ``'features.14'``, ``'14'`` or ``14`` into
    ``(index_in_features, display_name)``. Raises ``UserError`` when invalid."""
    n_layers = len(model.features)
    index = None
    if isinstance(layer, int):
        index = layer
    elif isinstance(layer, str):
        key = layer.strip().lower()
        if key in VGG16_CONV_LAYERS:
            index = VGG16_CONV_LAYERS[key]
        else:
            tail = key[len("features."):] if key.startswith("features.") else key
            if tail.isdigit():
                index = int(tail)

    if index is None or not (0 <= index < n_layers):
        raise UserError(f"Invalid layer: {layer!r}.\n{available_layers_text()}")
    return index, _INDEX_TO_NAME.get(index, f"features.{index}")


def forward_to_layers(
    model: nn.Module, x: torch.Tensor, indices: List[int]
) -> Dict[int, torch.Tensor]:
    """Run ``model.features`` only as far as needed and return the activations
    at the requested layer indices (``{index: tensor of shape (N, C, H, W)}``)."""
    wanted = set(indices)
    last = max(wanted)
    out: Dict[int, torch.Tensor] = {}
    h = x
    for i, layer in enumerate(model.features):
        h = layer(h)
        if i in wanted:
            out[i] = h
        if i == last:
            break
    return out
