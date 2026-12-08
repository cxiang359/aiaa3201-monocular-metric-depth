"""E0 step 1 (local): pick exactly the E1 frames and write one manifest per dataset for Depth Pro 2 inference.

Manifest entry per clip: dict(name, dataset, frames=[dict(key, rgb, K=[fx, fy, cx, cy] at the RGB resolution)]).
  arkit  rgb = arkit/<vid>/wide/<key>.png (the server unzips the same upsampling zips from Apple's CDN)
  tum    RGB frame nearest in time to each selected depth frame, copied into the pack
  eth3d  undistorted JPG resized by 1/4 into the pack; K = undistorted pinhole K scaled by the same factor

    python part3/structfocal/e0_pack.py --out ~/p3_data/e0_pack
"""
import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e1_data import K_TUM, ROOT, _even  # noqa: E402


def arkit(out, n=30, sub="arkit"):
    clips = []
    for vid in sorted(os.listdir(f"{ROOT}/{sub}")):
        d = f"{ROOT}/{sub}/{vid}"
        files = sorted(glob.glob(f"{d}/highres_depth/*.png"))
        if not files or not os.path.isdir(f"{d}/wide_intrinsics"):
            continue
        intr = {os.path.basename(p)[:-7]: p for p in glob.glob(f"{d}/wide_intrinsics/*.pincam")}
        keys = sorted(intr, key=lambda k: float(k.split("_")[1]))
        kt = np.array([float(k.split("_")[1]) for k in keys])
        fr = []
        for f in _even(files, n):
            k = os.path.basename(f)[:-4]
            kk = k if k in intr else keys[int(np.abs(kt - float(k.split("_")[1])).argmin())]
            _, _, fx, fy, cx, cy = np.loadtxt(intr[kk])
            fr.append(dict(key=k, rgb=f"{sub}/{vid}/wide/{k}.png", K=[fx, fy, cx, cy]))
        clips.append(dict(name=f"arkit_{vid}", dataset="arkit", sub=sub, frames=fr))
    return clips


def tum(out, n=30):
    clips = []
    for d in sorted(glob.glob(f"{ROOT}/tum/rgbd_dataset_freiburg3_*")):
        if not os.path.isdir(d):
            continue
        name = "tum_" + os.path.basename(d).replace("rgbd_dataset_", "")
        rgb = sorted(glob.glob(f"{d}/rgb/*.png"))
        rt = np.array([float(os.path.basename(p)[:-4]) for p in rgb])
        fr = []
        os.makedirs(f"{out}/tum/{name}", exist_ok=True)
        for f in _even(sorted(glob.glob(f"{d}/depth/*.png")), n):
            t = float(os.path.basename(f)[:-4])
            j = int(np.abs(rt - t).argmin())
            dst = f"tum/{name}/{os.path.basename(rgb[j])}"
            shutil.copy(rgb[j], f"{out}/{dst}")
            fr.append(dict(key=os.path.basename(f)[:-4], rgb=dst, K=list(K_TUM["freiburg3"]),
                           dt=float(abs(rt[j] - t))))
        clips.append(dict(name=name, dataset="tum", frames=fr))
    return clips


K_BONN = [542.822841, 542.576870, 315.593520, 237.756098]


def _tum_list(p):
    return [l.split()[:2] for l in open(p) if not l.startswith("#") and l.strip()]


def bonn(out, start=30, n=120, step=4):
    """E2 test: Bonn RGB-D Dynamic, frames start..start+n every `step` (rgb/depth association as in gap_data)."""
    clips = []
    for d in sorted(glob.glob(f"{ROOT}/bonn/rgbd_bonn_*")):
        name = "bonn_" + os.path.basename(d).replace("rgbd_bonn_", "")
        rgb = _tum_list(f"{d}/rgb.txt")
        dep = _tum_list(f"{d}/depth.txt")
        rt = np.array([float(t) for t, _ in rgb])
        os.makedirs(f"{out}/bonn/{name}", exist_ok=True)
        fr = []
        for t, p in dep[start:start + n:step]:
            j = int(np.abs(rt - float(t)).argmin())
            dst = f"bonn/{name}/{os.path.basename(rgb[j][1])}"
            shutil.copy(f"{d}/{rgb[j][1]}", f"{out}/{dst}")
            fr.append(dict(key=os.path.basename(p)[:-4], rgb=dst, K=list(K_BONN), dt=float(abs(rt[j] - float(t)))))
        clips.append(dict(name=name, dataset="bonn", frames=fr))
    return clips


def eth3d(out, n=40, scale=0.25):
    clips = []
    for d in sorted(glob.glob(f"{ROOT}/eth3d/*")):
        cams = f"{d}/dslr_calibration_undistorted/cameras.txt"
        imgs = f"{d}/dslr_calibration_jpg/images.txt"
        if not (os.path.exists(cams) and os.path.exists(imgs)):
            continue
        K = {}
        for l in open(cams):
            if l.startswith("#") or not l.strip():
                continue
            p = l.split()
            K[p[0]] = [float(x) for x in p[4:8]]
        lines = [l for l in open(imgs) if not l.startswith("#")]
        im = sorted((l.split()[9], l.split()[8]) for l in lines[::2] if len(l.split()) >= 10)
        name = "eth3d_" + os.path.basename(d)
        os.makedirs(f"{out}/eth3d/{name}", exist_ok=True)
        fr = []
        for img, c in _even(im, n):
            src = f"{d}/images/dslr_images_undistorted/{os.path.basename(img)}"
            x = cv2.imread(src)
            h, w = x.shape[:2]
            W, H = int(round(w * scale)), int(round(h * scale))
            sx, sy = W / w, H / h
            dst = f"eth3d/{name}/{os.path.basename(img)[:-4]}.png"
            cv2.imwrite(f"{out}/{dst}", cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA))
            fx, fy, cx, cy = K[c]
            fr.append(dict(key=os.path.basename(img), rgb=dst,
                           K=[fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5]))
        clips.append(dict(name=name, dataset="eth3d", frames=fr))
    return clips


def _size(clip, fr, out):
    if clip["dataset"] == "arkit":
        return 1920, 1440
    if clip["dataset"] in ("tum", "bonn"):
        return 640, 480
    h, w = cv2.imread(f"{out}/{fr['rgb']}").shape[:2]
    return w, h


def crop_clips(clips, factors, out):
    """E3/E3b: centre crop by factor c without resizing (c = 1 keeps the full frame). GT focal (px) unchanged,
    principal point shifted by the window offset; frame['crop'] = [x0, y0, w, h] is applied to RGB on the server
    and to GT depth locally."""
    res = []
    for c in factors:
        for clip in clips:
            ds, vid = clip["dataset"], clip["name"].split("_", 1)[1]
            fr = []
            for f in clip["frames"]:
                W, H = _size(clip, f, out)
                w, h = int(round(W / c)), int(round(H / c))
                x0, y0 = (W - w) // 2, (H - h) // 2
                fr.append(dict(f, crop=[x0, y0, w, h], full=[W, H],
                               K=[f["K"][0], f["K"][1], f["K"][2] - x0, f["K"][3] - y0]))
            res.append(dict(name=f"{ds}c{int(round(c * 10))}_{vid}", dataset=ds, vid=vid, crop_factor=c, frames=fr,
                            **({"sub": clip["sub"]} if "sub" in clip else {})))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/p3_data/e0_pack"))
    ap.add_argument("--crop", type=float, nargs="*", help="E3: write a crop manifest (centre crop factors)")
    ap.add_argument("--sets", nargs="+", default=["arkit"])
    ap.add_argument("--manifest", default="manifest_e3.json")
    ap.add_argument("--test", action="store_true", help="E2 test set: arkit_test/ videos + Bonn")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.crop:
        if a.test:
            base = {c["name"]: c for c in arkit(a.out, sub="arkit_test") + bonn(a.out)}
        else:
            base = {c["name"]: c for c in json.load(open(f"{a.out}/manifest.json"))}
        man = crop_clips([c for c in base.values() if c["dataset"] in a.sets], a.crop, a.out)
        json.dump(man, open(f"{a.out}/{a.manifest}", "w"), indent=1)
        for c in man:
            print(c["name"], len(c["frames"]), c["frames"][0]["crop"], c["frames"][0]["K"])
        return
    man = arkit(a.out) + tum(a.out) + eth3d(a.out)
    json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1)
    for c in man:
        print(c["name"], len(c["frames"]), c["frames"][0]["K"])


if __name__ == "__main__":
    main()
