"""Map original PNG paths to the three RGB-hash caches created by infer_rgb.py."""
import argparse
import csv
import json
import os
from pathlib import Path

import e12d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path, help="folder of unique-stem PNG images")
    parser.add_argument("--rgb-manifest", type=Path, help="staged CSV with image_id and rgb columns")
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    lock = json.loads(Path(__file__).with_name("frozen_config.json").read_text())
    images = sorted(p for p in args.rgb.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not images or len({p.stem for p in images}) != len(images):
        parser.error("provide PNGs with unique stems")
    ids = {p.name: p.stem for p in images}
    if args.rgb_manifest:
        with args.rgb_manifest.open(newline="", encoding="utf-8") as source:
            manifest = list(csv.DictReader(source))
        ids = {Path(row["rgb"]).name: row["image_id"] for row in manifest}
        if set(ids) != {p.name for p in images} or len(ids) != len(manifest) or len(set(ids.values())) != len(ids):
            raise ValueError("RGB manifest must identify each PNG exactly once")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rgb in images:
        digest = e12d.file_sha(rgb)
        caches = [args.cache_root / name / lock["models"][name]["config_sha256"] / f"{digest}.npz"
                  for name in e12d.MODELS]
        missing = [name for name, cache in zip(e12d.MODELS, caches) if not cache.is_file()]
        if missing:
            raise FileNotFoundError(f"{rgb.stem}: missing caches for {', '.join(missing)}")
        rows.append([ids[rgb.name], *[os.path.relpath(p, args.out.parent) for p in [rgb, *caches]]])
    with args.out.open("x", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("image_id", "rgb", *e12d.MODELS))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
