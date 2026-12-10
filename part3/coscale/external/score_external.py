"""Score sealed predictions on KITTI, ETH3D and DIODE (CPU only; predictions never see labels)."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

METHODS = ("dp2_hplus", "moge2", "ma_student", "coscale_s", "coscale_sv", "coscale_hf1",
           "coscale", "student_fill", "coscale_lr")  # = coscale.variants.METHODS
CAP = {"diode": 350., "kitti": 80., "eth3d": 100.}
LOW = .001


def array_sha(array):
    contiguous = np.asarray(array, dtype="<f8", order="C")
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def as_image_plane(array):
    return array[..., 0] if array.ndim == 3 and array.shape[2] == 1 else array


def truth(dataset, path, shape, mask_path=None, *, diode_geometry=None):
    if dataset == "diode":
        if diode_geometry not in {"axial", "converted_axial"}:
            raise ValueError("DIODE geometry unverified; refuse scoring")
        depths = as_image_plane(np.load(path, allow_pickle=False, mmap_mode="r"))
        mask = as_image_plane(np.load(mask_path, allow_pickle=False, mmap_mode="r"))
        if mask.shape != shape or np.any((mask != 0) & (mask != 1)):
            raise ValueError("DIODE mask shape or encoding")
        if depths.dtype.kind != "f" or depths.dtype.itemsize != 4:
            raise ValueError("DIODE expected float32 depths")
    elif dataset == "kitti":
        with Image.open(path) as im:
            encoded = np.asarray(im)
            if im.format != "PNG" or im.mode not in ("I;16", "I;16L", "I;16B", "I"):
                raise ValueError("KITTI expected single-channel uint16 PNG")
        if encoded.min() < 0 or encoded.max() > 65535:
            raise ValueError("KITTI depth outside uint16")
        depths, mask = encoded.astype(np.float64) / 256., None
    elif dataset == "eth3d":
        if path.stat().st_size != 4 * shape[0] * shape[1]:
            raise ValueError("ETH3D depth byte count does not match image")
        depths, mask = np.memmap(path, dtype="<f4", shape=shape, mode="r"), None
    else:
        raise ValueError("unknown dataset")
    if depths.shape != shape:
        raise ValueError("unaligned RGB and truth")
    return depths, mask


def metrics(depths, predicted, mask, cap, block_rows=128):
    if depths.shape != predicted.shape or depths.ndim != 2:
        raise ValueError("unaligned prediction and truth")
    pixels, good = 0, 0
    absrel_sum, se_sum = 0., 0.
    for start in range(0, depths.shape[0], block_rows):
        z0 = depths[start:start + block_rows]
        keep = np.isfinite(z0) & (z0 >= LOW) & (z0 <= cap)
        if mask is not None:
            keep &= mask[start:start + block_rows] == 1
        z = z0[keep].astype(np.float64)
        d = predicted[start:start + block_rows][keep].astype(np.float64)
        d = np.clip(np.nan_to_num(d, nan=LOW, neginf=LOW, posinf=cap), LOW, cap)
        delta = np.abs(d-z)
        pixels += len(z)
        good += int(np.count_nonzero(np.maximum(d/z, z/d) < 1.25))
        absrel_sum += float(np.sum(delta/z))
        se_sum += float(np.sum(delta**2))
    if not pixels:
        raise ValueError("no valid truth pixels")
    return {"pixels": pixels, "absrel": absrel_sum/pixels,
            "delta1": good/pixels, "rmse": (se_sum/pixels)**.5}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        raise ValueError("no report rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--truth", type=Path, required=True,
                   help="dataset,image_id,scene,group,truth,mask,height,width,geometry")
    p.add_argument("--sealed", type=Path, required=True,
                   help="image_id,method,path,sha256; only sealed .npy arrays")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    targets, estimates = csv_rows(a.truth), csv_rows(a.sealed)
    ids = {r["image_id"] for r in targets}
    predictions = {(r["image_id"], r["method"]): r for r in estimates}
    if (not targets or len(ids) != len(targets) or len(predictions) != len(estimates)
            or predictions.keys() != {(i, m) for i in ids for m in METHODS}):
        raise ValueError("missing, extra or duplicate image-method pairs")
    rows = []
    for tr in targets:
        dataset, i = tr["dataset"], tr["image_id"]
        if not i or dataset not in CAP:
            raise ValueError("empty ID or unknown dataset")
        shape = int(tr["height"]), int(tr["width"])
        mpath = a.truth.parent / tr["mask"] if tr.get("mask") else None
        labels, mask = truth(dataset, a.truth.parent / tr["truth"], shape, mpath,
                             diode_geometry=tr.get("geometry"))
        for method in METHODS:
            sealed = predictions[i, method]
            d = np.load(a.sealed.parent / sealed["path"], allow_pickle=False, mmap_mode="r")
            if d.shape != shape or d.dtype.kind != "f" or array_sha(d) != sealed["sha256"]:
                raise ValueError(f"invalid or changed prediction {i}: {method}")
            for variant, cap in [("main", CAP[dataset])] + ([("joint80", 80.)] if dataset == "diode" else []):
                rows.append(dict(dataset=dataset, image_id=i, scene=tr["scene"],
                                 group=tr["group"], method=method, protocol=variant, cap_m=cap,
                                 **metrics(labels, d, mask, cap)))
    write_csv(a.out, rows)


if __name__ == "__main__":
    main()
