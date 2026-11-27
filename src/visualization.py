"""Matplotlib helpers. Every plot function can show inline (notebook) and/or save.

Each function returns the path the figure was saved to (or ``None``).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .feature_maps import normalize_map, select_channels
from .utils import resolve_output_path

ImageLike = Union[Image.Image, np.ndarray]


def _to_array(img: ImageLike) -> np.ndarray:
    return np.asarray(img) if isinstance(img, Image.Image) else img


def _finish(fig, save_path, show: bool, overwrite: bool, dpi: int) -> Optional[Path]:
    saved = None
    if save_path is not None:
        saved = resolve_output_path(save_path, overwrite)
        fig.savefig(saved, dpi=dpi, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return saved


def plot_image_grid(
    images: Sequence[ImageLike],
    titles: Optional[Sequence[str]] = None,
    ncols: int = 3,
    suptitle: Optional[str] = None,
    cell_size: float = 4.0,
    save_path=None,
    show: bool = True,
    overwrite: bool = False,
    dpi: int = 150,
) -> Optional[Path]:
    """Generic labelled image grid (used by most of the comparison plots)."""
    n = len(images)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell_size * ncols, cell_size * nrows * 0.85))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            ax.imshow(_to_array(images[i]))
            if titles:
                ax.set_title(titles[i], fontsize=11)
    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _finish(fig, save_path, show, overwrite, dpi)


def plot_original(img: ImageLike, title: str = "Original Image", **kwargs) -> Optional[Path]:
    return plot_image_grid([img], [title], ncols=1, cell_size=6, **kwargs)


def plot_feature_map_grid(
    fmap: torch.Tensor,
    layer_name: str,
    num_feature_maps: int = 16,
    mode: str = "top",
    cmap: str = "viridis",
    ncols: Optional[int] = None,
    save_path=None,
    show: bool = True,
    overwrite: bool = False,
    dpi: int = 150,
) -> Optional[Path]:
    """Grid of individual channels of one layer. ``fmap`` has shape (C, H, W)."""
    channels = select_channels(fmap, num_feature_maps, mode)
    n = len(channels)
    ncols = ncols or math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, ch in zip(axes, channels):
        ax.imshow(normalize_map(fmap[ch]), cmap=cmap)
        ax.set_title(f"ch {ch}", fontsize=9)
    c, h, w = fmap.shape
    fig.suptitle(
        f"Layer {layer_name}: {n} of {c} channels ({h}x{w}), selection = {mode}",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    return _finish(fig, save_path, show, overwrite, dpi)


def plot_layer_comparison(
    original: ImageLike,
    feature_maps: Dict[str, torch.Tensor],
    num_per_layer: int = 8,
    mode: str = "top",
    cmap: str = "viridis",
    save_path=None,
    show: bool = True,
    overwrite: bool = False,
    dpi: int = 150,
) -> Optional[Path]:
    """One row per layer: original image followed by that layer's top channels."""
    rows = len(feature_maps)
    cols = 1 + num_per_layer
    fig, axes = plt.subplots(rows, cols, figsize=(1.9 * cols, 2.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, (name, fmap) in enumerate(feature_maps.items()):
        c, h, w = fmap.shape
        axes[r, 0].imshow(_to_array(original))
        axes[r, 0].set_title(f"{name}\n{c}x{h}x{w}", fontsize=9, fontweight="bold")
        for k, ch in enumerate(select_channels(fmap, num_per_layer, mode)):
            axes[r, k + 1].imshow(normalize_map(fmap[ch]), cmap=cmap)
            axes[r, k + 1].set_title(f"ch {ch}", fontsize=8)
    fig.suptitle("Feature maps across network depth (shallow to deep)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _finish(fig, save_path, show, overwrite, dpi)


def feature_map_montage(
    fmap: torch.Tensor, num: int = 16, mode: str = "top", cmap: str = "viridis",
    cols: int = 4, tile: int = 128, pad: int = 4,
) -> np.ndarray:
    """Tile several channels into ONE RGB image (used in the final results grid)."""
    channels = select_channels(fmap, num, mode)
    cols = min(cols, len(channels))
    rows = math.ceil(len(channels) / cols)
    canvas = np.full((rows * (tile + pad) + pad, cols * (tile + pad) + pad, 3), 255, np.uint8)
    cm = plt.get_cmap(cmap)
    for i, ch in enumerate(channels):
        rgb = (cm(normalize_map(fmap[ch]))[..., :3] * 255).astype(np.uint8)
        rgb = np.asarray(Image.fromarray(rgb).resize((tile, tile), Image.BILINEAR))
        r, c = divmod(i, cols)
        y, x = pad + r * (tile + pad), pad + c * (tile + pad)
        canvas[y:y + tile, x:x + tile] = rgb
    return canvas


def plot_dream_progression(
    original: ImageLike,
    snapshots: Dict[int, ImageLike],
    layer_name: str = "",
    **kwargs,
) -> Optional[Path]:
    """Original -> dream after N iterations."""
    images = [original] + [snapshots[k] for k in sorted(snapshots)]
    titles = ["Original"] + [f"{k} iterations" for k in sorted(snapshots)]
    return plot_image_grid(
        images, titles, ncols=len(images),
        suptitle=f"Deep Dream progression ({layer_name})" if layer_name else "Deep Dream progression",
        cell_size=3.6, **kwargs,
    )


def plot_octave_progression(
    original: ImageLike, progression: Sequence[Tuple[str, ImageLike]], layer_name: str = "", **kwargs
) -> Optional[Path]:
    """Original -> result after each octave (small scale to full size)."""
    images = [original] + [img for _, img in progression]
    titles = ["Original"] + [label for label, _ in progression]
    return plot_image_grid(
        images, titles, ncols=len(images),
        suptitle=f"Multi-scale Deep Dream ({layer_name})" if layer_name else "Multi-scale Deep Dream",
        cell_size=3.6, **kwargs,
    )


def plot_layer_dreams(
    original: ImageLike, dreams: Dict[str, ImageLike], **kwargs
) -> Optional[Path]:
    """Original next to one dream per layer."""
    images = [original] + list(dreams.values())
    titles = ["Original"] + list(dreams.keys())
    return plot_image_grid(
        images, titles, ncols=len(images), suptitle="Deep Dream: effect of the chosen layer",
        cell_size=3.6, **kwargs,
    )


def plot_loss_curve(losses: Sequence[float], layer_name: str = "", save_path=None,
                    show: bool = True, overwrite: bool = False, dpi: int = 150) -> Optional[Path]:
    """Objective value per iteration (it should go UP: gradient ascent)."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(range(1, len(losses) + 1), losses, linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective L(x)")
    ax.set_title(f"Objective during gradient ascent {layer_name}".strip())
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _finish(fig, save_path, show, overwrite, dpi)


def plot_final_results(items: Sequence[Tuple[str, ImageLike]], ncols: int = 3, **kwargs) -> Optional[Path]:
    """Clean results grid, e.g. Original / Feature Maps / dreams."""
    return plot_image_grid(
        [img for _, img in items], [title for title, _ in items], ncols=ncols,
        suptitle="Deep Dream & Feature Map Visualizer: results", cell_size=5.0, **kwargs,
    )
