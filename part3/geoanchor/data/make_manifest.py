"""Training manifest (S1 fixed-zoom clips, mode V) from the downloaded ARKitScenes Training scenes.

Per scene: `--frames` (10) evenly spaced frames of the upsampling subset (~20, spread over the scan), K from the nearest
wide_intrinsics .pincam (as e0_pack.py). Samples per scene: z = 1.0 plus `--zooms` (2) log-uniform z in [1, 3];
for z > 1 the crop mode is "crop" (no resize, as the dev / test sets) or "crop_resize" (scaled back with a random
interpolation, optional mild sharpening / JPEG) with probability 1/2 each, to remove the blur shortcut (design 6.3).
Frames are first downscaled to `--base_w` (960) wide. 10 % of scenes (by visit id hash) form `val` (early stopping only).

    ~/p3_gap/env/bin/python part3/geoanchor/data/make_manifest.py --root ~/p3_data --out ~/p3_gap/geoanchor/manifests
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from data.splits import assert_no_leak, folds  # noqa: E402
from data.zoom import center_crop_box, sample_zoom, scale_K, transform_K  # noqa: E402
from paths import MANIFESTS  # noqa: E402


def scene_frames(root, vid):
    d = f"{root}/arkit_train/{vid}"
    imgs = sorted(glob.glob(f"{d}/wide/*.png"), key=lambda p: float(os.path.basename(p)[:-4].split("_")[1]))
    intr = {os.path.basename(p)[:-7]: p for p in glob.glob(f"{d}/wide_intrinsics/*.pincam")}
    if not imgs or not intr:
        return []
    keys = sorted(intr, key=lambda k: float(k.split("_")[1]))
    kt = np.array([float(k.split("_")[1]) for k in keys])
    out = []
    for p in imgs:
        k = os.path.basename(p)[:-4]
        kk = k if k in intr else keys[int(np.abs(kt - float(k.split("_")[1])).argmin())]
        _, _, fx, fy, cx, cy = np.loadtxt(intr[kk])
        out.append(dict(key=k, rgb=f"arkit_train/{vid}/wide/{k}.png", K=[fx, fy, cx, cy]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/p3_data"))
    ap.add_argument("--out", default=MANIFESTS)
    ap.add_argument("--zooms", type=int, default=2, help="zoomed samples per scene besides z = 1")
    ap.add_argument("--frames", type=int, default=10, help="frames per clip, evenly spaced over the scan")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--base_w", type=int, default=960, help="resize the 1920x1440 frames to this width first "
                    "(DP2-H at 1920 px costs ~1.5-4 s/frame; 0 = keep native)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fd = folds()
    rng = np.random.default_rng(a.seed)
    clips = []
    vids = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{a.root}/arkit_train/*/.done"))
    for vid in vids:
        frames = scene_frames(a.root, vid)
        if len(frames) > a.frames:
            frames = [frames[i] for i in np.linspace(0, len(frames) - 1, a.frames).round().astype(int)]
        if len(frames) < 2:
            continue
        H0, W0 = cv2.imread(f"{a.root}/{frames[0]['rgb']}", cv2.IMREAD_UNCHANGED).shape[:2]
        W, H = (a.base_w, int(round(H0 * a.base_w / W0))) if a.base_w else (W0, H0)
        if a.base_w:
            frames = [dict(f, K=scale_K(f["K"], W / W0, H / H0), base=[W, H]) for f in frames]
        visit = fd[vid][0]
        split = "val" if int(hashlib.md5(visit.encode()).hexdigest(), 16) % 1000 < a.val_frac * 1000 else "train"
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
            clips.append(dict(name=f"arkitt_{vid}_s{i}", dataset="arkit_train", vid=vid, visit=visit, split=split,
                              crop_factor=round(z, 4), crop_mode=mode, mode="V", sample_type="S1", frames=fr))
    assert_no_leak(clips)
    json.dump(clips, open(f"{a.out}/train.json", "w"))
    n = {s: sum(c["split"] == s for c in clips) for s in ("train", "val")}
    print(f"{len(vids)} scenes -> {len(clips)} clips {n}; frames/clip median "
          f"{np.median([len(c['frames']) for c in clips]):.0f}")


if __name__ == "__main__":
    main()
