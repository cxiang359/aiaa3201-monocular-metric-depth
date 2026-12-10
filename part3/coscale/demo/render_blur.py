"""Render a side-by-side depth-aware blur on an image you can use."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def load_depth(path, image_size):
    item = np.load(path, allow_pickle=False)
    if isinstance(item, np.lib.npyio.NpzFile):
        with item as archive:
            depth = archive["depth"]
            mask = archive["mask"] if "mask" in archive.files else np.ones(depth.shape, dtype=bool)
    else:
        depth = item
        mask = np.ones(depth.shape, dtype=bool)
    if depth.shape != (image_size[1], image_size[0]) or mask.shape != depth.shape:
        raise ValueError(f"Depth or mask geometry differs from RGB: {path}")
    return depth, mask


def blur(rgb, blurred, depth, mask, threshold, transition):
    valid = mask.astype(bool) & np.isfinite(depth) & (depth > 0)
    alpha = np.zeros(depth.shape, dtype=float)
    alpha[valid] = np.clip((depth[valid] - threshold) / transition, 0, 1)
    weight = alpha[..., None]
    return Image.fromarray(np.rint((1 - weight) * rgb + weight * blurred).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("--hplus", required=True, type=Path, help="H+ .npy or .npz")
    parser.add_argument("--coscale", required=True, type=Path, help="CoScale .npy or .npz")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=2.75, help="metres")
    parser.add_argument("--transition", type=float, default=0.5, help="metres")
    parser.add_argument("--radius", type=float, default=10, help="pixels")
    args = parser.parse_args()
    if (not np.isfinite([args.threshold, args.transition, args.radius]).all()
            or min(args.threshold, args.transition, args.radius) <= 0):
        parser.error("threshold, transition and radius must be finite and positive")
    with Image.open(args.rgb) as handle:
        image = handle.convert("RGB")
    width, height = image.size
    rgb = np.asarray(image, dtype=float)
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(args.radius)), dtype=float)
    hplus = load_depth(args.hplus, image.size)
    coscale = load_depth(args.coscale, image.size)
    panels = [image, blur(rgb, blurred, *hplus, args.threshold, args.transition),
              blur(rgb, blurred, *coscale, args.threshold, args.transition)]
    result = Image.new("RGB", (width * 3, height + 28), "#171d27")
    draw = ImageDraw.Draw(result)
    for col, (label, panel) in enumerate(zip(("Original RGB", "H+ depth blur", "CoScale depth blur"), panels)):
        result.paste(panel, (width * col, 28))
        draw.text((width * col + 6, 6), label, fill="white")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as output:
        result.save(output, "PNG")


if __name__ == "__main__":
    main()
