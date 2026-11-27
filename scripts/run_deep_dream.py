#!/usr/bin/env python
"""Run multi-scale Deep Dream from the command line.

Examples
--------
    python scripts/run_deep_dream.py
    python scripts/run_deep_dream.py --image data/input/example.jpg --layer conv4_3 --iterations 40
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.deep_dream import DreamConfig, deep_dream_octaves  # noqa: E402
from src.model import load_vgg16, resolve_layer  # noqa: E402
from src.preprocessing import load_image, pil_to_tensor, tensor_to_pil  # noqa: E402
from src.utils import (  # noqa: E402
    UserError, find_input_image, get_device, load_config, resolve_path,
    safe_name, save_pil, set_seed,
)
from src.visualization import plot_image_grid  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Deep Dream with a frozen VGG16 (gradient ascent on the image).")
    p.add_argument("--config", default=None, help="Path to a YAML config (default: configs/config.yaml)")
    p.add_argument("--image", default=None, help="Input image (default: first image in data/input/)")
    p.add_argument("--layer", default=None, help="e.g. conv4_3 or features.28")
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--octaves", type=int, default=None)
    p.add_argument("--octave-scale", type=float, default=None)
    p.add_argument("--jitter", type=int, default=None)
    p.add_argument("--max-size", type=int, default=None, help="Shrink the longest image side to this many pixels")
    p.add_argument("--cpu", action="store_true", help="Force CPU even if a GPU is available")
    p.add_argument("--no-pretrained", action="store_true", help="Random weights (smoke test only)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    dd = cfg.get("deep_dream", {})
    overrides = {
        "layer": args.layer, "iterations": args.iterations,
        "learning_rate": args.learning_rate, "octaves": args.octaves,
        "octave_scale": args.octave_scale, "jitter": args.jitter,
    }
    dd.update({k: v for k, v in overrides.items() if v is not None})
    dream_cfg = DreamConfig.from_dict(dd)
    dream_cfg.validate()

    set_seed(cfg.get("seed", 42))
    device = get_device(prefer_gpu=not args.cpu)
    print(f"Device: {device}")

    image_path = Path(args.image) if args.image else find_input_image(cfg["image"]["input_dir"])
    max_size = args.max_size or cfg["image"].get("max_size")
    img = load_image(image_path, max_size)
    print(f"Image: {image_path.name} ({img.width}x{img.height})")

    pretrained = cfg["model"].get("pretrained", True) and not args.no_pretrained
    model = load_vgg16(device, pretrained=pretrained)
    _, layer_name = resolve_layer(model, dream_cfg.layer)  # validates the layer early
    print(f"Layer: {layer_name} | iterations={dream_cfg.iterations} lr={dream_cfg.learning_rate} "
          f"octaves={dream_cfg.octaves} scale={dream_cfg.octave_scale} jitter={dream_cfg.jitter}")

    result, _ = deep_dream_octaves(model, pil_to_tensor(img, device), dream_cfg)
    dream_img = tensor_to_pil(result)

    out_root = resolve_path(cfg.get("output", {}).get("dir", "outputs"))
    overwrite = args.overwrite or cfg.get("output", {}).get("overwrite", False)
    stem = f"dream_{safe_name(layer_name)}_{dream_cfg.iterations}it_{dream_cfg.octaves}oct"
    dream_path = save_pil(dream_img, out_root / "deep_dream" / f"{stem}.png", overwrite)
    cmp_path = plot_image_grid(
        [img, dream_img], ["Original", f"Deep Dream ({layer_name})"], ncols=2,
        save_path=out_root / "comparisons" / f"{stem}_comparison.png",
        show=False, overwrite=overwrite,
    )
    print(f"Saved dream:      {dream_path}")
    print(f"Saved comparison: {cmp_path}")


if __name__ == "__main__":
    try:
        main()
    except UserError as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
