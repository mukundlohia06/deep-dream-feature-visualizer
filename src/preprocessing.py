"""Image <-> tensor conversion.

Representations used throughout the project:

    PIL image          RGB, uint8, what you load from disk / display
    RGB NumPy array    (H, W, 3) uint8 in [0, 255]
    normalized tensor  (1, 3, H, W) float, ImageNet mean/std applied
    optimized tensor   the normalized tensor that Deep Dream updates in place
    display image      (H, W, 3) float in [0, 1] (for Matplotlib)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from .utils import UserError

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path: Union[str, Path], max_size: Optional[int] = None) -> Image.Image:
    """Load an image as RGB, optionally shrinking the longest side to ``max_size``."""
    path = Path(path)
    if not path.is_file():
        raise UserError(
            f"Input image not found: {path}\nPlace an image inside data/input/"
        )
    try:
        img = Image.open(path)
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise UserError(
            f"Could not read {path.name} as an image. Use a valid jpg/png/webp file."
        ) from exc
    img = img.convert("RGB")
    if max_size and max(img.size) > max_size:
        scale = max_size / max(img.size)
        new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(new_size, Image.LANCZOS)
    return img


def pil_to_numpy(img: Image.Image) -> np.ndarray:
    """PIL -> RGB uint8 array of shape (H, W, 3)."""
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _stats(device=None, dtype=torch.float32):
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    return mean, std


def numpy_to_tensor(arr: np.ndarray, device: Optional[torch.device] = None) -> torch.Tensor:
    """RGB uint8 array -> normalized tensor of shape (1, 3, H, W)."""
    t = torch.from_numpy(arr.copy()).float().div(255.0).permute(2, 0, 1).unsqueeze(0)
    mean, std = _stats(dtype=t.dtype)
    t = (t - mean) / std
    return t.to(device) if device is not None else t


def pil_to_tensor(img: Image.Image, device: Optional[torch.device] = None) -> torch.Tensor:
    """PIL -> normalized tensor (1, 3, H, W)."""
    return numpy_to_tensor(pil_to_numpy(img), device)


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Normalized tensor -> display image, float (H, W, 3) in [0, 1]."""
    t = t.detach().cpu().float()
    if t.dim() == 4:
        t = t[0]
    mean, std = _stats()
    t = t.unsqueeze(0) * std + mean
    return t[0].clamp(0, 1).permute(1, 2, 0).numpy()


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Normalized tensor -> PIL image."""
    return Image.fromarray((tensor_to_numpy(t) * 255).round().astype(np.uint8))


def valid_range(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel (low, high) bounds of the normalized tensor that correspond to
    pixel values in [0, 1]."""
    mean, std = _stats(t.device, t.dtype)
    return (0 - mean) / std, (1 - mean) / std


def clamp_to_valid(t: torch.Tensor) -> torch.Tensor:
    """Keep the optimised image inside the displayable pixel range."""
    lo, hi = valid_range(t)
    return torch.max(torch.min(t, hi), lo)


def resize_tensor(t: torch.Tensor, size_hw: Tuple[int, int]) -> torch.Tensor:
    """Bilinear resize of a (1, 3, H, W) tensor to ``(height, width)``."""
    if tuple(t.shape[-2:]) == tuple(size_hw):
        return t
    shrinking = size_hw[0] < t.shape[-2] or size_hw[1] < t.shape[-1]
    return F.interpolate(
        t, size=size_hw, mode="bilinear", align_corners=False, antialias=shrinking
    )
