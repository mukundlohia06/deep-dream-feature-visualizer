"""General helpers: config, device selection, paths, saving, error type."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class UserError(Exception):
    """A predictable problem (bad path, bad layer name, ...) with a readable message.

    Scripts catch this and print the message without a traceback.
    """


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return CUDA if available (and wanted), otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Make jitter and any other randomness reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(path: Union[str, Path]) -> Path:
    """Resolve a path relative to the project root (absolute paths are kept)."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Optional[Union[str, Path]] = None) -> dict:
    """Load the YAML configuration file."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise UserError(f"Config file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise UserError(f"Could not parse config file {path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise UserError(f"Config file {path} must contain a YAML mapping.")
    return cfg


def find_input_image(input_dir: Union[str, Path] = "data/input") -> Path:
    """Return the first image found in ``input_dir`` (alphabetical order)."""
    folder = resolve_path(input_dir)
    candidates = []
    if folder.is_dir():
        candidates = sorted(
            p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
    if not candidates:
        raise UserError(
            "Input image not found.\n"
            f"Place an image (jpg/png/...) inside {folder}\n"
            "See data/README.md for royalty-free sources such as Unsplash."
        )
    return candidates[0]


def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_output_path(path: Union[str, Path], overwrite: bool = False) -> Path:
    """Create the parent folder; if the file exists and overwrite is False,
    append ``_001``, ``_002``, ... so previous experiments are kept."""
    path = Path(path)
    ensure_dir(path.parent)
    if overwrite or not path.exists():
        return path
    counter = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{counter:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def save_pil(img: Image.Image, path: Union[str, Path], overwrite: bool = False) -> Path:
    """Save a PIL image and return the path actually used."""
    out = resolve_output_path(path, overwrite)
    img.save(out)
    return out


def safe_name(layer_name: str) -> str:
    """Turn a layer name such as ``features.28`` into a filename-friendly string."""
    return str(layer_name).replace(".", "_").replace("/", "_")
