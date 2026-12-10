"""E7 (part3/structfocal-plan.md section 21): Depth Pro 2 vs Depth Pro 2 + StructFocal on the NYU-Depth V2 official
test split (654 images) under the course NYU protocol (part2/metric_depth/protocol.py on branch part1a-2a):
no scale alignment, prediction clipped to [0.001, 10] m, Eigen crop [45:471, 41:601] (full-frame coordinates)
intersected with the zoom window, 0.001 < GT < 10, full resolution, per-image metrics averaged over images.

Zoom: centre crop 1.0x / 1.5x / 2x without resizing (as E3). Depth Pro 2 single-image mode with its own focal.
Ours: StructFocal on the single image (E2 parameters), frozen one-sided gate tau = 1.15.

    # server, GPU: Depth Pro 2 inverse depth + focal for every image and zoom
    env/bin/python e7_nyu.py infer --h5 ~/p3_data/nyu/x/val/official --splits ~/p3_data/nyu/splits.mat --out ~/p3_gap/e7_raw
    # server, CPU: StructFocal + scoring
    env/bin/python e7_nyu.py eval --h5 ... --raw ~/p3_gap/e7_raw --out ~/p3_gap/e7
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FX_NYU = 518.8579011745019
EIGEN = (45, 471, 41, 601)  # y0, y1, x0, x1 (half-open), full 480x640 frame
DMIN, DMAX, TAU = 0.001, 10.0, 1.15
ZOOMS = (1.0, 1.5, 2.0)
Q = ("abs_rel", "delta1", "rmse")


def test_files(h5dir, splits):
    """The 654 official test images; file names are the 1-based labeled-set index, checked against testNdxs."""
    from scipy.io import loadmat
    sp = loadmat(splits)
    test = set(int(x) for x in np.asarray(sp["testNdxs"]).ravel())
    train = set(int(x) for x in np.asarray(sp["trainNdxs"]).ravel())
    files = sorted(glob.glob(f"{h5dir}/*.h5"))
    idx = [int(os.path.basename(f)[:-3]) for f in files]
    assert len(test) == 654 and not (test & train), "bad official split"
    assert set(idx) == test, f"h5 files != official test split ({len(set(idx) & test)} of 654 match, {len(idx)} files)"
    return files


def load(f):
    import h5py
    with h5py.File(f, "r") as h:
        rgb = np.array(h["rgb"]).transpose(1, 2, 0).copy()  # 3,H,W -> H,W,3 RGB uint8
        gt = np.array(h["depth"]).astype(np.float64)
    assert rgb.shape == (480, 640, 3) and gt.shape == (480, 640)
    return rgb, gt


def window(c, W=640, H=480):
    w, h = int(round(W / c)), int(round(H / c))
    return (W - w) // 2, (H - h) // 2, w, h


def infer(a):
    import cv2
    import torch
    from depth_pro_2 import create_model_and_transforms
    os.makedirs(a.out, exist_ok=True)
    files = test_files(a.h5, a.splits)
    model, transform = create_model_and_transforms(a.model)
    model = model.to("cuda").eval()
    dev = next(model.parameters()).device
    for c in ZOOMS:
        dst = f"{a.out}/{a.model}_z{int(round(c * 10))}.npz"
        if os.path.exists(dst):
            continue
        invs, fs, keys = [], [], []
        x0, y0, w, h = window(c)
        for k, f in enumerate(files):
            rgb, _ = load(f)
            img = rgb[y0:y0 + h, x0:x0 + w].copy()
            with torch.no_grad():
                x = transform(img).to(dev)
                inv = model.predict_inverse_depth(x[None])[0].float().cpu().numpy().squeeze()
                fp = float(model.fov.focal_length_px(x[None]))
            if inv.shape != (h, w):
                inv = cv2.resize(inv, (w, h), interpolation=cv2.INTER_LINEAR)
            invs.append(inv.astype(np.float32))
            fs.append(fp)
            keys.append(os.path.basename(f)[:-3])
            if k % 100 == 0:
                print(f"z{c} {k}/{len(files)} f {fp:.1f}", flush=True)
        np.savez_compressed(dst, inv=np.stack(invs), f=np.array(fs), W=w, H=h, window=np.array([x0, y0, w, h]),
                            keys=np.array(keys))
        print(f"saved {dst}: f median {np.median(fs):.1f} (GT {FX_NYU:.1f})", flush=True)


def course_metrics(pred, gt, valid):
    p = np.clip(pred[valid], DMIN, DMAX)
    g = gt[valid]
    r = np.maximum(p / g, g / p)
    return dict(abs_rel=float(np.mean(np.abs(p - g) / g)), delta1=float(np.mean(r < 1.25)),
                rmse=float(np.sqrt(np.mean((p - g) ** 2))))


def one(args):
    f, inv, fp, win = args
    import e1_planes
    from e0_struct import struct_focal
    x0, y0, w, h = win
    _, gt_full = load(f)
    full = np.zeros((480, 640), bool)
    y_0, y_1, x_0, x_1 = EIGEN
    full[y_0:y_1, x_0:x_1] = True
    gt = gt_full[y0:y0 + h, x0:x0 + w]
    valid = full[y0:y0 + h, x0:x0 + w] & np.isfinite(gt) & (gt > DMIN) & (gt < DMAX)
    e1_planes.RNG = np.random.default_rng(0)
    fs, info = struct_focal(inv[None].astype(np.float64), 1, w, h, fp)
    adopt = fs is not None and fs / fp >= TAU
    inv64 = np.maximum(inv.astype(np.float64), 1e-8)
    depth = lambda fx: fx / (w * inv64)
    m = {"dp2": course_metrics(depth(fp), gt, valid),
         "ours": course_metrics(depth(fs if adopt else fp), gt, valid),
         "gt_focal": course_metrics(depth(FX_NYU), gt, valid)}
    return dict(image=os.path.basename(f)[:-3], f_dp2=fp, f_struct=fs, adopted=bool(adopt), n_votes=info["n_votes"],
                valid_pixels=int(valid.sum()), err_dp2_pct=100 * (fp / FX_NYU - 1),
                err_struct_pct=None if fs is None else 100 * (fs / FX_NYU - 1), metrics=m)


def mean(rows, k):
    return {q: float(np.mean([r["metrics"][k][q] for r in rows])) for q in Q}


def not_worse(g, b):
    g, b = ({q: round(v[q], 3) for q in Q} for v in (g, b))
    return g["abs_rel"] <= b["abs_rel"] and g["delta1"] >= b["delta1"] and g["rmse"] <= b["rmse"]


def evaluate(a):
    os.makedirs(a.out, exist_ok=True)
    files = {os.path.basename(f)[:-3]: f for f in test_files(a.h5, a.splits)}
    rows, groups = [], {}
    for c in ZOOMS:
        z = np.load(f"{a.raw}/{a.model}_z{int(round(c * 10))}.npz")
        win = tuple(int(v) for v in z["window"])
        inv, fz = z["inv"], z["f"]  # NpzFile decompresses on every access: load once
        jobs = [(files[str(k)], inv[i], float(fz[i]), win) for i, k in enumerate(z["keys"])]
        with Pool(a.workers) as p:
            R = p.map(one, jobs, chunksize=4)
        for r in R:
            r["zoom"] = c
        rows += R
        b, g, o = mean(R, "dp2"), mean(R, "ours"), mean(R, "gt_focal")
        groups[f"{c}x"] = dict(n=len(R), adopted=int(sum(r["adopted"] for r in R)),
                               no_votes=float(np.mean([r["f_struct"] is None for r in R])),
                               dp2_focal_err_median_pct=float(np.median([r["err_dp2_pct"] for r in R])),
                               struct_focal_err_median_pct=float(np.median([r["err_struct_pct"] for r in R
                                                                            if r["err_struct_pct"] is not None] or [np.nan])),
                               dp2=b, ours=g, gt_focal=o, abs_rel_change_pct=100 * (g["abs_rel"] / b["abs_rel"] - 1),
                               not_worse=not_worse(g, b))
        G = groups[f"{c}x"]
        print(f"{c}x n={G['n']} adopted {G['adopted']} no-votes {G['no_votes']:.2f}  DP2 focal err {G['dp2_focal_err_median_pct']:+.1f}%"
              f"  struct err {G['struct_focal_err_median_pct']:+.1f}%  AbsRel {b['abs_rel']:.3f}->{g['abs_rel']:.3f}"
              f" ({G['abs_rel_change_pct']:+.1f}%)  d1 {b['delta1']:.3f}->{g['delta1']:.3f}  RMSE {b['rmse']:.3f}->{g['rmse']:.3f}"
              f"  [GT focal {o['abs_rel']:.3f} / {o['delta1']:.3f} / {o['rmse']:.3f}]  not_worse={G['not_worse']}", flush=True)
    b, g = mean(rows, "dp2"), mean(rows, "ours")
    c1 = all(G["not_worse"] for G in groups.values())
    pooled_ok = round(g["delta1"], 3) >= round(b["delta1"], 3) and round(g["rmse"], 3) <= round(b["rmse"], 3)
    c2 = all(groups[k]["abs_rel_change_pct"] <= -10 for k in ("1.5x", "2.0x")) and pooled_ok
    out = dict(tau=TAU, fx_gt=FX_NYU, protocol="course NYU (Eigen crop, 0.001-10 m, no alignment, per-image mean)",
               groups=groups, pooled=dict(dp2=b, ours=g), criterion1=bool(c1), criterion2=bool(c2), rows=rows)
    print(f"pooled AbsRel {b['abs_rel']:.3f}->{g['abs_rel']:.3f}  d1 {b['delta1']:.3f}->{g['delta1']:.3f}  "
          f"RMSE {b['rmse']:.3f}->{g['rmse']:.3f}\ncriterion 1 (no group worse): {c1}   criterion 2: {c2}")
    json.dump(out, open(f"{a.out}/e7_summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["infer", "eval"])
    ap.add_argument("--h5", default=os.path.expanduser("~/p3_data/nyu/x/val/official"))
    ap.add_argument("--splits", default=os.path.expanduser("~/p3_data/nyu/splits.mat"))
    ap.add_argument("--model", default="depthpro2-h")
    ap.add_argument("--raw", default=os.path.expanduser("~/p3_gap/e7_raw"))
    ap.add_argument("--out", default=os.path.expanduser("~/p3_gap/e7_raw"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    infer(a) if a.cmd == "infer" else evaluate(a)


if __name__ == "__main__":
    main()
