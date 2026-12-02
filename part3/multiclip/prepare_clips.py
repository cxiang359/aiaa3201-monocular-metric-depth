"""Build the extra evaluation clips in one common layout (Part 3, multi-clip study).

For every clip, writes <out>/<clip>/
    frames.npz     uint8 RGB [N,H,W,3], longest side <= --max_res (same reader rule as the required clip)
    meta.json      source, fps, frame range, ground-truth type
    gt_depth.npz   (only clips with ground truth) float32 metric depth [N,H,W] in meters, 0 = invalid,
                   resized to the frame size with nearest neighbour

Sources (see part3/multiclip/README.md for where they come from):
    davis   DAVIS 2017 480p clips (mp4, 24 fps)               no ground truth
    tokyo   Video-Depth-Anything example Tokyo-Walk_rgb.mp4    no ground truth
    sintel  MPI Sintel clean, DepthCrafter eval format         depth (the npz key says disparity)
    tum     TUM RGB-D (Sturm et al. 2012), first N frames      Kinect depth png / 5000
    bonn    Bonn RGB-D Dynamic, frames 30..30+N (DepthCrafter) Kinect depth png / 5000

    python part3/multiclip/prepare_clips.py --data ~/p3_data --out results/raw/clips
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np


def resize_max(img, max_res, interp=cv2.INTER_AREA):
    h, w = img.shape[:2]
    if max_res > 0 and max(h, w) > max_res:
        s = max_res / max(h, w)
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)
    return img


def read_mp4(path, max_len, max_res, vda_root):
    """Same reader as the required clip (VDA read_video_frames), OpenCV fallback."""
    try:
        sys.path.insert(0, os.path.abspath(vda_root))
        from utils.dc_utils import read_video_frames
        frames, fps = read_video_frames(path, max_len, -1, max_res)
        return np.asarray(frames), float(fps), "vda"
    except ImportError:
        cap = cv2.VideoCapture(path)
        fps, out = cap.get(cv2.CAP_PROP_FPS), []
        while len(out) < max_len:
            ok, f = cap.read()
            if not ok:
                break
            out.append(resize_max(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), max_res))
        return np.stack(out), float(fps), "opencv"


def tum_assoc(seq_dir, max_dt=0.02):
    parse = lambda t: [(float(l.split()[0]), l.split()[1]) for l in open(t) if l.strip() and not l.startswith("#")]  # noqa: E731
    exists = lambda f: os.path.exists(os.path.join(seq_dir, f))  # noqa: E731  (a few listed files are missing)
    rgb = [r for r in parse(os.path.join(seq_dir, "rgb.txt")) if exists(r[1])]
    dep = [d for d in parse(os.path.join(seq_dir, "depth.txt")) if exists(d[1])]
    dts = np.array([d[0] for d in dep])
    out = []
    for ts, f in rgb:
        j = int(np.argmin(np.abs(dts - ts)))
        if abs(dts[j] - ts) < max_dt:
            out.append((f, dep[j][1]))
    return out


def read_rgbd(seq_dir, start, n, max_res):
    pairs = tum_assoc(seq_dir)[start:start + n]
    rgb, gt = [], []
    for fr, fd in pairs:
        im = cv2.cvtColor(cv2.imread(os.path.join(seq_dir, fr)), cv2.COLOR_BGR2RGB)
        d = cv2.imread(os.path.join(seq_dir, fd), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
        im = resize_max(im, max_res)
        if d.shape != im.shape[:2]:
            d = cv2.resize(d, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        rgb.append(im), gt.append(d)
    return np.stack(rgb), np.stack(gt), [p[0] for p in pairs]


def save(out_dir, frames, meta, gt=None):
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "frames.npz"), frames=frames)
    if gt is not None:
        np.savez_compressed(os.path.join(out_dir, "gt_depth.npz"), depth=gt.astype(np.float32))
    meta.update({"num_frames": int(len(frames)), "height": int(frames.shape[1]), "width": int(frames.shape[2]),
                 "color_order": "RGB", "has_gt": gt is not None})
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    print(os.path.basename(out_dir), json.dumps({k: meta[k] for k in ("num_frames", "height", "width", "fps", "has_gt")}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.expanduser("~/p3_data"))
    p.add_argument("--out", default="results/raw/clips")
    p.add_argument("--vda_root", default="external/Video-Depth-Anything")
    p.add_argument("--max_res", type=int, default=640)
    p.add_argument("--max_len", type=int, default=110, help="frames per clip (DepthCrafter/VDA use 110)")
    p.add_argument("--only", nargs="*", default=None, help="restrict to these sources")
    args = p.parse_args()
    want = lambda s: args.only is None or s in args.only  # noqa: E731

    if want("davis"):
        for f in sorted(glob.glob(os.path.join(args.data, "davis", "*.mp4"))):
            fr, fps, rd = read_mp4(f, args.max_len, args.max_res, args.vda_root)
            name = os.path.basename(f)[:-4]
            save(os.path.join(args.out, f"davis_{name}"), fr,
                 {"source": "DAVIS 2017 480p (emirkisa/DAVIS-2017-480p-mp4)", "video": f, "fps": fps, "reader": rd, "gt": None})
    if want("tokyo"):
        f = os.path.join(args.vda_root, "assets/example_videos/Tokyo-Walk_rgb.mp4")
        fr, fps, rd = read_mp4(f, args.max_len, args.max_res, args.vda_root)
        save(os.path.join(args.out, "vda_tokyo_walk"), fr,
             {"source": "Video-Depth-Anything example video", "video": f, "fps": fps, "reader": rd, "gt": None})
    if want("sintel"):
        for f in sorted(glob.glob(os.path.join(args.data, "sintel", "*_rgb_left.mp4"))):
            name = os.path.basename(f).replace("_rgb_left.mp4", "")
            fr, fps, rd = read_mp4(f, args.max_len, args.max_res, args.vda_root)
            z = np.load(f.replace("_rgb_left.mp4", "_disparity.npz"))
            # Despite the key name "disparity", this file stores DEPTH (Sintel scene units): its rank
            # correlation with DA V2's inverse-depth output is -0.9 on every clip (checked 2026-12-02).
            gt = z[z.files[0]].astype(np.float32)[: len(fr)]
            gt = gt.reshape(len(gt), *gt.shape[-2:])  # stored as [T, 1, H, W]
            gt = np.where(np.isfinite(gt) & (gt > 0) & (gt < 1e6), gt, 0.0).astype(np.float32)
            gt = np.stack([cv2.resize(g, (fr.shape[2], fr.shape[1]), interpolation=cv2.INTER_NEAREST) for g in gt])
            save(os.path.join(args.out, f"sintel_{name}"), fr,
                 {"source": "MPI Sintel clean (Alexhe101/sintel_eval, DepthCrafter format)", "video": f, "fps": fps,
                  "reader": rd, "gt": "depth as stored in the *_disparity.npz file (synthetic, dense, Sintel scene units)", "gt_npz_key": z.files[0]}, gt)
    for src, start, label in (("tum", 0, "TUM RGB-D"), ("bonn", 30, "Bonn RGB-D Dynamic")):
        if not want(src):
            continue
        for seq in sorted(glob.glob(os.path.join(args.data, src, "*", "rgb.txt"))):
            seq = os.path.dirname(seq)
            fr, gt, names = read_rgbd(seq, start, args.max_len, args.max_res)
            short = os.path.basename(seq).replace("rgbd_dataset_", "").replace("rgbd_bonn_", "")
            save(os.path.join(args.out, f"{src}_{short}"), fr,
                 {"source": label, "sequence": seq, "fps": 30.0, "first_rgb": names[0], "last_rgb": names[-1],
                  "start_index": start, "gt": "Kinect depth png / 5000 (m), 0 = missing"}, gt)


if __name__ == "__main__":
    main()
