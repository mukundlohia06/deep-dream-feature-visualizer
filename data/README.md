# Input images

Put the image you want to explore in `data/input/` (jpg, png, webp, bmp, tiff).
The notebook and `scripts/run_deep_dream.py` use the **first image (alphabetically)** in that folder unless you pass `--image`.

No image is bundled with this repository, so there are no licensing problems.

## Where to get a royalty-free image

- [Unsplash](https://unsplash.com): free to use under the Unsplash License
- [Pexels](https://www.pexels.com)
- [Wikimedia Commons](https://commons.wikimedia.org): check the license of each file

Tips:
- Images with rich texture (clouds, foliage, buildings, landscapes, skies) give the most interesting dreams.
- Large photos are automatically shrunk to `image.max_size` (default 512 px) in `configs/config.yaml`. Raise it for more detail, lower it for faster CPU runs.
- Everything in `data/input/` except `.gitkeep` is git-ignored on purpose. Do not commit large or copyrighted files.
