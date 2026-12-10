"""Audit three model cache directories without importing torch or using CUDA."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from score_external import csv_rows, write_csv

MODELS = ("hplus", "moge", "student")


def check(path, rgb_sha, config_sha, shape):
    if not path.is_file():
        return "missing"
    try:
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["rgb_sha256"].item()) != rgb_sha:
                return "wrong_rgb"
            if str(cache["config_sha256"].item()) != config_sha:
                return "wrong_config"
            depth, mask = cache["depth"], cache["mask"]
            if (depth.shape != shape or mask.shape != shape or depth.dtype.kind != "f"
                    or mask.dtype.kind != "b" or not np.any(mask & np.isfinite(depth) & (depth > 0))):
                return "bad_arrays"
            focal = float(cache["focal_px"].item())
            if not np.isfinite(focal) or focal <= 0:
                return "bad_focal"
    except (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError, zipfile.BadZipFile):
        return "unreadable"
    return "hit"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rgb_manifest", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("cache_root", type=Path, help="hplus/, moge/, student/ under this path")
    p.add_argument("inventory", type=Path)
    a = p.parse_args()
    lock = json.loads(a.config.read_text(encoding="utf-8"))
    images, rows = csv_rows(a.rgb_manifest), []
    if not images or len({r["image_id"] for r in images}) != len(images):
        raise ValueError("need nonempty, unique image list")
    for r in images:
        name = Path(r["rgb"])
        if name.name != r["rgb"] or name.suffix.lower() != ".png":
            raise ValueError("expected a staged PNG name")
        shape = int(r["height"]), int(r["width"])
        for model in MODELS:
            path = a.cache_root / model / name.with_suffix(".npz")
            digest = lock["models"][model]["config_sha256"]
            rows.append(dict(image_id=r["image_id"], rgb=name.name, model=model,
                             rgb_sha256=r["rgb_sha256"], config_sha256=digest,
                             state=check(path, r["rgb_sha256"], digest, shape)))
    write_csv(a.inventory, rows)
    for model in MODELS:
        missing = sum(row["state"] != "hit" for row in rows if row["model"] == model)
        print(f"{model}: {len(images)-missing}/{len(images)} hits; {missing} new forwards")


if __name__ == "__main__":
    main()
