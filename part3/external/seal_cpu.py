"""Seal one small batch from pinned RGB-only model caches; never read labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from score_external import METHODS, array_sha, csv_rows, write_csv
from stage_rgb import file_sha


def write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_array(path, array):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            np.save(f, array, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def verified_existing(stamp, identity, shape, folder):
    try:
        saved = json.loads(stamp.read_text())
        if saved["identity"] != identity or set(saved["arrays"]) != set(METHODS):
            return None
        for method in METHODS:
            q = saved["arrays"][method]
            path = folder / q["path"]
            if path.parent != folder or path.name != f"{stamp.stem}_{METHODS.index(method):02d}.npy":
                return None
            a = np.load(path, allow_pickle=False, mmap_mode="r")
            if a.shape != shape or a.dtype.kind != "f" or array_sha(a) != q["sha256"]:
                return None
        return saved
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="batch CSV: image_id,rgb,hplus,moge,student")
    parser.add_argument("--baseline", type=Path, required=True, help="pinned Round 4 directory")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    import sys
    sys.path.insert(0, str(a.baseline.resolve()))
    import comparators
    import e12d
    if tuple(comparators.NAMES) != METHODS:
        raise ValueError("not the frozen nine-method comparator")
    config = a.baseline / "frozen_config.json"
    lock = json.loads(config.read_text())
    engine = hashlib.sha256("".join(file_sha(a.baseline / n) for n in
                               ("comparators.py", "e12d.py", "repair.py", "fusion.py",
                                "frozen_config.json")).encode()).hexdigest()
    rows = csv_rows(a.inputs)
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("need nonempty unique image batch")
    a.out.mkdir(exist_ok=True, parents=True)
    sealed, branches = [], []
    for row in rows:
        if set(row) != {"image_id", "rgb", *e12d.MODELS}:
            raise ValueError("unexpected input columns: labels or scene are not allowed")
        i = row["image_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", i):
            raise ValueError(f"bad image ID: {i}")
        rgb = a.inputs.parent / row["rgb"]
        paths = [a.inputs.parent / row[k] for k in e12d.MODELS]
        from PIL import Image
        with Image.open(rgb) as handle:
            shape = handle.size[::-1]
        identity = [engine, file_sha(rgb), *(file_sha(p) for p in paths)]
        stamp = a.out / (i + ".json")
        saved = verified_existing(stamp, identity, shape, a.out)
        if saved is None:
            vals = e12d.cache_inputs(rgb, paths, lock)
            out, audit = comparators.predictions(vals, lock["fusion"])
            arrays = {}
            for index, (method, array) in enumerate(out.items()):
                name = f"{i}_{index:02d}.npy"
                digest = array_sha(array)
                save_array(a.out / name, array)
                if array_sha(np.load(a.out / name, mmap_mode="r", allow_pickle=False)) != digest:
                    raise ValueError("write verification failed")
                arrays[method] = {"path": name, "sha256": digest}
            saved = dict(identity=identity, arrays=arrays, audit=audit)
            write_json(stamp, saved)
            del out, vals
        sealed.extend(dict(image_id=i, method=m, **saved["arrays"][m]) for m in METHODS)
        branches.append(dict(image_id=i, **saved["audit"]))
    write_csv(a.out / "sealed.csv", sealed)
    write_csv(a.out / "branches.csv", branches)


if __name__ == "__main__":
    main()
