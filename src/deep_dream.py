"""Deep Dream: gradient ascent on the INPUT image of a frozen CNN.

Objective:      L(x) = mean( F(x) )           F = activations of the chosen layer
Update rule:    x_{t+1} = x_t + eta * dL/dx_t  (gradient ASCENT, weights untouched)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .model import forward_to_layers, model_device, resolve_layer
from .preprocessing import clamp_to_valid, resize_tensor
from .utils import UserError

MIN_OCTAVE_SIZE = 48  # smallest allowed side (pixels) of the lowest octave


@dataclass
class DreamConfig:
    layer: str = "features.28"
    iterations: int = 40
    learning_rate: float = 0.01
    octaves: int = 3
    octave_scale: float = 1.4
    jitter: int = 8
    objective: str = "mean"  # "mean" or "l2" (mean of squares)

    @classmethod
    def from_dict(cls, d: dict) -> "DreamConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known})

    def validate(self) -> None:
        if self.iterations < 1:
            raise UserError("iterations must be >= 1.")
        if self.learning_rate <= 0:
            raise UserError("learning_rate must be > 0.")
        if self.octaves < 1:
            raise UserError("octaves must be >= 1.")
        if self.octave_scale <= 1.0 and self.octaves > 1:
            raise UserError("octave_scale must be > 1.0 when using several octaves.")
        if self.jitter < 0:
            raise UserError("jitter must be >= 0.")
        if self.objective not in ("mean", "l2"):
            raise UserError("objective must be 'mean' or 'l2'.")


def _objective(activation: torch.Tensor, kind: str) -> torch.Tensor:
    return activation.pow(2).mean() if kind == "l2" else activation.mean()


def gradient_ascent(
    model: nn.Module,
    x: torch.Tensor,
    layer_index: int,
    iterations: int,
    learning_rate: float,
    jitter: int = 8,
    objective: str = "mean",
    snapshot_iterations: Sequence[int] = (),
    progress: bool = False,
    desc: str = "",
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], List[float]]:
    """Core loop. Returns ``(dreamed image, {iteration: snapshot}, loss history)``.

    Only ``x`` is updated. The model's parameters have requires_grad=False.
    """
    device = model_device(model)
    x = x.detach().clone().to(device)
    snapshots: Dict[int, torch.Tensor] = {}
    losses: List[float] = []
    wanted = set(snapshot_iterations)

    iterator = range(1, iterations + 1)
    if progress:
        iterator = tqdm(iterator, desc=desc, leave=False)

    for step in iterator:
        # Random shift (jitter) reduces grid artefacts and tiling patterns.
        ox, oy = (int(torch.randint(-jitter, jitter + 1, (1,))) for _ in range(2)) if jitter else (0, 0)
        x_j = torch.roll(x, shifts=(oy, ox), dims=(2, 3)).requires_grad_(True)

        activation = forward_to_layers(model, x_j, [layer_index])[layer_index]
        loss = _objective(activation, objective)
        loss.backward()                      # gradient w.r.t. the INPUT image
        grad = x_j.grad

        # Normalise so the step size does not depend on the layer's activation scale.
        grad = grad / (grad.abs().mean() + 1e-8)

        with torch.no_grad():
            x_j = x_j + learning_rate * grad  # gradient ASCENT
            x = torch.roll(x_j, shifts=(-oy, -ox), dims=(2, 3))
            x = clamp_to_valid(x)

        losses.append(float(loss.item()))
        if step in wanted:
            snapshots[step] = x.detach().cpu().clone()

    return x.detach(), snapshots, losses


def deep_dream_basic(
    model: nn.Module,
    image_tensor: torch.Tensor,
    layer,
    iterations: int = 40,
    learning_rate: float = 0.01,
    jitter: int = 8,
    objective: str = "mean",
    snapshot_iterations: Sequence[int] = (10, 20, 40),
    progress: bool = True,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], List[float]]:
    """Simplest Deep Dream: one layer, one scale."""
    index, name = resolve_layer(model, layer)
    snaps = [s for s in snapshot_iterations if s <= iterations]
    return gradient_ascent(
        model, image_tensor, index, iterations, learning_rate, jitter,
        objective, snaps, progress, desc=f"dream {name}",
    )


def deep_dream_octaves(
    model: nn.Module,
    image_tensor: torch.Tensor,
    config: DreamConfig,
    progress: bool = True,
) -> Tuple[torch.Tensor, List[Tuple[str, torch.Tensor]]]:
    """Multi-scale Deep Dream.

    The image is dreamed from the smallest scale up. After each octave the
    "detail" that the dream added (dream - original at that scale) is upscaled
    and added to the next, larger original, so low-frequency patterns found at
    small scales are refined by finer details at larger scales.

    Returns ``(final tensor, [(label, tensor after each octave), ...])``.
    """
    config.validate()
    index, name = resolve_layer(model, config.layer)
    device = model_device(model)
    base = image_tensor.detach().to(device)
    height, width = base.shape[-2:]

    octaves = config.octaves
    while octaves > 1 and min(height, width) / (config.octave_scale ** (octaves - 1)) < MIN_OCTAVE_SIZE:
        octaves -= 1
    if octaves != config.octaves:
        warnings.warn(
            f"Image is too small for {config.octaves} octaves; using {octaves}."
        )

    sizes = [
        (max(1, round(height / config.octave_scale ** k)),
         max(1, round(width / config.octave_scale ** k)))
        for k in range(octaves - 1, -1, -1)
    ]

    detail = torch.zeros(1, 3, *sizes[0], device=device)
    progression: List[Tuple[str, torch.Tensor]] = []
    dreamed = base

    for i, size in enumerate(sizes):
        original = resize_tensor(base, size)
        if i > 0:
            detail = resize_tensor(detail, size)
        start = clamp_to_valid(original + detail)
        dreamed, _, _ = gradient_ascent(
            model, start, index, config.iterations, config.learning_rate,
            config.jitter, config.objective, progress=progress,
            desc=f"octave {i + 1}/{len(sizes)} {size[1]}x{size[0]}",
        )
        detail = dreamed - original
        progression.append((f"Octave {i + 1}/{len(sizes)} ({size[1]}x{size[0]})", dreamed.cpu()))

    return dreamed.cpu(), progression
