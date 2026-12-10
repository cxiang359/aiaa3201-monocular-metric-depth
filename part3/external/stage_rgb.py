"""Stage an explicit source manifest without applying EXIF rotation."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile

from PIL import Image, ImageChops, __version__ as pillow_version

from score_external import csv_rows, write_csv


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(src, dest):
    src_sha = file_sha(src)
    with Image.open(src) as handle:
        is_png = handle.format == "PNG"
        if not is_png and handle.format != "JPEG":
            raise ValueError(f"not PNG or JPEG: {src}")
        source = handle.convert("RGB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    def verified(path):
        try:
            if is_png:
                return file_sha(path) == src_sha
            with Image.open(path) as candidate:
                return (candidate.format == "PNG" and candidate.mode == "RGB"
                        and candidate.size == source.size and not candidate.getexif()
                        and ImageChops.difference(source, candidate).getbbox() is None)
        except (OSError, ValueError):
            return False
    if not verified(dest):
        fd, temp_name = tempfile.mkstemp(dir=dest.parent, suffix=".png")
        os.close(fd)
        temp = Path(temp_name)
        try:
            if is_png:
                shutil.copyfile(src, temp)
            else:
                source.info.clear()
                source.save(temp, format="PNG")
            if not verified(temp):
                raise ValueError(f"staging does not preserve RGB: {src}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    return dict(source_sha256=src_sha, rgb_sha256=file_sha(dest),
                width=source.width, height=source.height, pillow=pillow_version)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, help="image_id,source, relative to CSV")
    p.add_argument("staged", type=Path)
    a = p.parse_args()
    sources = csv_rows(a.sources)
    ids = [r["image_id"] for r in sources]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids):
        raise ValueError("IDs must be unique, nonempty and filename-safe")
    rows = []
    for n, r in enumerate(sources, 1):
        name = f"{n:06d}.png"
        rows.append(dict(image_id=r["image_id"], rgb=name,
                         **stage(a.sources.parent / r["source"], a.staged / name)))
    write_csv(a.staged / "rgb_manifest.csv", rows)


if __name__ == "__main__":
    main()
