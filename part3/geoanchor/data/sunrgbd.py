"""SUN RGB-D as a second, multi-camera training source (stage 1b): Kinect v1 (B3DO), Kinect v2, RealSense, Xtion.

The NYU-Depth V2 subset (SUNRGBD/kv1/NYUdata) is excluded entirely: NYU is a test set (E7). No SUN RGB-D image is in
any dev / test set of this project. Only RGB + intrinsics are used (no depth: GeoAnchor needs no depth labels).

Each sample folder holds image/<name>.jpg and intrinsics.txt (3x3 K, row-major). Images of the same sub-dataset
with identical K are grouped, in sorted order, into pseudo-clips of `--clip_len` images: different scenes seen
by one camera with one focal, like a video's frames (the module pools evidence across frames of one camera).
Zooms per clip: z = 1 plus `--zooms` log-uniform z in [1, 3], crop / crop_resize as in make_manifest.py. Images wider
than 960 px are first resized to 960 (`base`). 10 % of pseudo-clips (hash of the first folder) go to `val`.

    python part3/geoanchor/data/sunrgbd.py extract --zip <SUNRGBD.zip> --out <dir>
    python part3/geoanchor/data/sunrgbd.py manifest --root <dir> --max_images 4000
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from data.zoom import center_crop_box, sample_zoom, scale_K, transform_K  # noqa: E402
from paths import MANIFESTS  # noqa: E402

EXCLUDE = ("kv1/NYUdata",)


def cmd_extract(a):
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
        keep = [n for n in names if not any(f"/{e}/" in n for e in EXCLUDE)
                and (n.endswith("/intrinsics.txt") or ("/image/" in n and n.lower().endswith((".jpg", ".png"))))]
        for n in keep:
            dst = os.path.join(a.out, n)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                with open(dst, "wb") as f:
                    f.write(z.read(n))
    print(f"extracted {len(keep)} files (NYUdata excluded)")


def samples(root):
    out = []
    for d, _, files in os.walk(root):
        if "intrinsics.txt" not in files or not os.path.isdir(f"{d}/image"):
            continue
        rel = os.path.relpath(d, root)
        if any(e in rel for e in EXCLUDE):
            continue
        imgs = sorted(f for f in os.listdir(f"{d}/image") if f.lower().endswith((".jpg", ".png")))
        if not imgs:
            continue
        K = np.loadtxt(f"{d}/intrinsics.txt").reshape(-1)
        if K.size < 9:
            continue
        fx, fy, cx, cy = K[0], K[4], K[2], K[5]
        parts = rel.split(os.sep)  # rel = <sensor>/<subset>/... (root = .../SUNRGBD)
        sub = "/".join(parts[:2])
        out.append(dict(dir=d, rel=rel, sub=sub, rgb=f"{d}/image/{imgs[0]}", K=[fx, fy, cx, cy]))
    return out


def cmd_manifest(a):
    rng = np.random.default_rng(a.seed)
    S = samples(a.root)
    assert not any("NYUdata" in s["rel"] for s in S)
    groups = defaultdict(list)
    for s in S:
        groups[(s["sub"], tuple(round(v, 2) for v in s["K"]))].append(s)
    clips_src = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda s: s["rel"])
        for i in range(0, len(g) - a.clip_len + 1, a.clip_len):
            clips_src.append(g[i:i + a.clip_len])
    rng.shuffle(clips_src)
    clips_src = clips_src[: a.max_images // a.clip_len]
    clips = []
    for k, src in enumerate(clips_src):
        H0, W0 = cv2.imread(src[0]["rgb"]).shape[:2]
        sc = min(1.0, a.base_w / W0)
        W, H = int(round(W0 * sc)), int(round(H0 * sc))
        frames = []
        for s in src:
            f = dict(key=s["rel"].replace("/", "__"), rgb=s["rgb"], K=scale_K(s["K"], W / W0, H / H0) if sc < 1 else s["K"])
            if sc < 1:
                f["base"] = [W, H]
            frames.append(f)
        split = "val" if int(hashlib.md5(src[0]["rel"].encode()).hexdigest(), 16) % 1000 < 100 else "train"
        zs = [1.0] + [sample_zoom(rng) for _ in range(a.zooms)]
        for i, z in enumerate(zs):
            mode = "crop" if z == 1.0 or rng.random() < 0.5 else "crop_resize"
            interp = str(rng.choice(["area", "bilinear", "bicubic"])) if mode == "crop_resize" else "none"
            post = {}
            if mode == "crop_resize":
                if rng.random() < 0.3:
                    post["sharpen"] = float(rng.uniform(0.2, 0.6))
                if rng.random() < 0.3:
                    post["jpeg_q"] = int(rng.integers(80, 96))
            box = center_crop_box(W, H, z)
            fr = []
            for f in frames:
                g = dict(f, K_orig=f["K"], full=[W, H])
                if z != 1.0:
                    g.update(crop=box, resize=interp, post=post, K=transform_K(f["K"], box, interp, (W, H)))
                fr.append(g)
            clips.append(dict(name=f"sun_{k:04d}_s{i}", dataset="sunrgbd", sub=src[0]["sub"], split=split,
                              crop_factor=round(z, 4), crop_mode=mode, mode="V", sample_type="S1", frames=fr))
    json.dump(clips, open(f"{MANIFESTS}/sun.json", "w"))
    cams = defaultdict(int)
    for s in clips_src:
        cams[s[0]["sub"]] += len(s)
    print(f"{len(S)} samples, {len(clips_src)} pseudo-clips -> {len(clips)} clips; images per sub-dataset {dict(cams)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "manifest"])
    ap.add_argument("--zip")
    ap.add_argument("--out")
    ap.add_argument("--root")
    ap.add_argument("--max_images", type=int, default=4000)
    ap.add_argument("--clip_len", type=int, default=5)
    ap.add_argument("--zooms", type=int, default=1)
    ap.add_argument("--base_w", type=int, default=960)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd_extract(a) if a.cmd == "extract" else cmd_manifest(a)


if __name__ == "__main__":
    main()
