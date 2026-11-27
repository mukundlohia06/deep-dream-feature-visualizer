"""Feature-map extraction from intermediate convolutional layers."""
from __future__ import annotations

from typing import Dict, List, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

from .model import forward_to_layers, model_device, resolve_layer


def extract_feature_maps(
    model: nn.Module, tensor: torch.Tensor, layers: Sequence[Union[str, int]]
) -> Dict[str, torch.Tensor]:
    """Forward ``tensor`` through the network and return ``{layer_name: (C, H, W)}``
    activations (on CPU). Works for names like ``conv3_3`` or ``features.14``."""
    resolved = [resolve_layer(model, layer) for layer in layers]
    indices = [idx for idx, _ in resolved]
    with torch.no_grad():
        acts = forward_to_layers(model, tensor.to(model_device(model)), indices)
    return {name: acts[idx][0].detach().cpu() for idx, name in resolved}


def select_channels(fmap: torch.Tensor, num: int, mode: str = "top") -> List[int]:
    """Choose which channels to display.

    ``mode='first'`` -> channels 0..N-1.
    ``mode='top'``   -> the N channels with the highest mean activation, which
                        skips "dead" channels that stay (almost) zero.
    The count is capped at the number of channels the layer really has.
    """
    channels = fmap.shape[0]
    num = max(1, min(int(num), channels))
    if mode == "first":
        return list(range(num))
    scores = fmap.flatten(1).mean(dim=1)
    return torch.argsort(scores, descending=True)[:num].tolist()


def normalize_map(channel: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Min-max normalise a single 2-D channel to [0, 1] (all-zero maps stay zero)."""
    arr = channel.detach().cpu().numpy() if isinstance(channel, torch.Tensor) else channel
    arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)
