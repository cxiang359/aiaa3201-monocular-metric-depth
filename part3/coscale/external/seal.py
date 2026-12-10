"""Seal the nine methods for one batch of external images from cached predictions; never reads labels."""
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
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))  # make the coscale package importable
    from coscale import pipeline as cs, variants
    if tuple(variants.METHODS) != METHODS:
        raise ValueError("not the frozen nine-method comparison")
    lock = cs.load_lock()
    # Resume stamps are tied to the exact method code and configuration.
    engine = hashlib.sha256("".join(file_sha(root / n) for n in
                               ("coscale/variants.py", "coscale/pipeline.py", "coscale/consensus_scale.py",
                                "coscale/invalid_pixels.py", "coscale/local_repair.py",
                                "frozen/frozen_config.json")).encode()).hexdigest()
    rows = csv_rows(a.inputs)
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("need nonempty unique image batch")
    a.out.mkdir(exist_ok=True, parents=True)
    sealed, branches = [], []
    for row in rows:
        if set(row) != {"image_id", "rgb", *cs.MODELS}:
            raise ValueError("unexpected input columns: labels or scene are not allowed")
        i = row["image_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", i):
            raise ValueError(f"bad image ID: {i}")
        rgb = a.inputs.parent / row["rgb"]
        paths = [a.inputs.parent / row[k] for k in cs.MODELS]
        from PIL import Image
        with Image.open(rgb) as handle:
            shape = handle.size[::-1]
        identity = [engine, file_sha(rgb), *(file_sha(p) for p in paths)]
        stamp = a.out / (i + ".json")
        saved = verified_existing(stamp, identity, shape, a.out)
        if saved is None:
            vals = cs.cache_inputs(rgb, paths, lock)
            out, audit = variants.predictions(vals, lock["fusion"])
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
