"""Read-only, dataset-specific official archive manifest checks."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile

from score_external import write_csv

KITTI_ID = re.compile(r"(\d{4}_\d{2}_\d{2}_drive_\d+)_sync_groundtruth_depth_\d+_image_0[23]\.png\Z")
DIODE_ID = re.compile(r"\d{5}_\d{5}_(?:indoors|outdoor)_\d{3}_\d{3}\Z")


def kitti(path):
    parts = {"image": {}, "groundtruth_depth": {}}
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            tokens = PurePosixPath(member.filename).parts
            if len(tokens) < 3 or tokens[-3] != "val_selection_cropped" or tokens[-2] not in parts:
                continue
            name = tokens[-1]
            if not name.endswith(".png"):
                continue
            match = KITTI_ID.fullmatch(name)
            if not match or name in parts[tokens[-2]]:
                raise ValueError(f"unknown or duplicate KITTI ID: {name}")
            parts[tokens[-2]][name] = member
        ids = parts["image"].keys()
        if len(ids) != 1000 or ids != parts["groundtruth_depth"].keys():
            raise ValueError("KITTI official RGB/GT counts or IDs differ")
        rows = []
        for name in sorted(ids):
            rgb, gt = (parts[k][name] for k in parts)
            row = dict(image_id=name[:-4], group=KITTI_ID.fullmatch(name)[1],
                       rgb=rgb.filename, truth=gt.filename)
            for kind, entry in (("rgb", rgb), ("truth", gt)):
                with archive.open(entry) as f:
                    row[kind+"_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            rows.append(row)
    return rows


def diode(path):
    suffixes = {"_depth_mask.npy": "mask", "_depth.npy": "truth", ".png": "rgb"}
    assets = {}
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            tokens = PurePosixPath(item.name).parts
            leaf = tokens[-1]
            for suffix, kind in suffixes.items():
                if leaf.endswith(suffix):
                    name = leaf[:-len(suffix)]
                    if not DIODE_ID.fullmatch(name):
                        raise ValueError(f"unrecognized DIODE ID: {leaf}")
                    scene, scan, domain = name.split("_")[:3]
                    if tuple(tokens[-4:-1]) != (domain, "scene_"+scene, "scan_"+scan):
                        raise ValueError(f"DIODE path-ID mismatch: {item.name}")
                    row = assets.setdefault(name, dict(image_id=name, group=scene+"_"+scan,
                                                       scene=scene, domain=domain))
                    if kind in row:
                        raise ValueError(f"duplicate DIODE member: {item.name}")
                    row[kind] = item.name
                    with archive.extractfile(item) as f:
                        row[kind+"_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
                    break
    if not assets or any(not all(k in r for k in suffixes.values()) for r in assets.values()):
        raise ValueError("incomplete DIODE triplets")
    fields = ("image_id", "group", "scene", "domain", "rgb", "truth", "mask",
              "rgb_sha256", "truth_sha256", "mask_sha256")
    print(dict(Counter(r["domain"] for r in assets.values())))
    return [{k: r[k] for k in fields} for _, r in sorted(assets.items())]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("diode", "kitti"))
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = {"diode": diode, "kitti": kitti}[a.dataset](a.archive)
    write_csv(a.out, result)
    print(len(result), "paired")
