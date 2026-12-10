"""Video self-calibration of the focal length from a metric depth model's own predictions (no GT, no training).

Why it works: Depth Pro 2 predicts focal-normalized inverse depth inv (depth = f / (W * inv)). Back-projecting a
pixel gives X = (u - cx) / (W * inv), Y = (v - cy) / (W * inv), Z = f / (W * inv): changing f only stretches
the point cloud along the optical axis. Between two frames the camera moves rigidly, so only the right f lets
the two clouds of matched pixels overlap after one rigid transform. We scan f, fit a rigid transform
(Kabsch, RANSAC) on 3D-3D matches for many frame pairs, and keep the f with the smallest residual.

Input: the `video` (or `pred`) raw npz written by gap_run.py --raw (depth float16 + focal used), and the
clip frames for matching. Output: estimated focal per clip, and the metric depth re-scaled to it
(exact for Depth Pro 2: depth is proportional to f).

    python part3/focal_gap/focal_selfcal.py --raw ~/p3_gap/raw --model dp2-h --setting video \
        --clips bonn:balloon2 --data ~/p3_data --out ~/p3_gap/results_selfcal
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_metrics import clip_metrics  # noqa: E402
from gap_run import load_clip  # noqa: E402


def kabsch(A, B):
    """Rigid R, t minimizing |R A + t - B| (rows are points)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def rigid_residual(A, B, iters=200, thr=0.05, rng=None):
    """RANSAC rigid fit; residual = median relative 3D error of the inlier refit (scale-free)."""
    rng = rng or np.random.default_rng(0)
    n = len(A)
    best = None
    scale = np.median(np.linalg.norm(B, axis=1))
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        R, t = kabsch(A[idx], B[idx])
        r = np.linalg.norm(A @ R.T + t - B, axis=1) / scale
        inl = r < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 10:
        return np.nan
    R, t = kabsch(A[best], B[best])
    return float(np.median(np.linalg.norm(A @ R.T + t - B, axis=1) / scale))


def backproject(p, inv_map, W, cx, cy, f):
    inv = inv_map[p[:, 1].astype(int), p[:, 0].astype(int)]
    s = 1.0 / (W * np.maximum(inv, 1e-8))
    return np.c_[(p[:, 0] - cx) * s, (p[:, 1] - cy) * s, f * s], inv > 1e-6


def rotation_deg(A, B):
    R, _ = kabsch(A, B)
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def estimate_focal(frames, inv, ks=(10, 20, 30), step=3, fgrid=None, f_ref=None, min_rot=2.0, min_sharp=0.03):
    """Scan f; return (f_hat or None if unobservable, fgrid, aggregated curve, #pairs used, diagnostics).

    Only rotation makes f observable (a pure translation of a cloud stretched along Z is still rigid), so
    pairs are kept only if the camera rotates by >= min_rot degrees (measured at f_ref). Each pair's curve is
    divided by its minimum before averaging, and the result is rejected if the aggregated curve is too flat
    (relative rise from the minimum to +-25% of it below min_sharp)."""
    H, W = frames.shape[1:3]
    cx, cy = W / 2, H / 2
    fgrid = np.arange(0.5, 1.6, 0.02) * max(H, W) if fgrid is None else fgrid
    f_ref = float(np.median(fgrid)) if f_ref is None else f_ref
    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    feats = [orb.detectAndCompute(g, None) for g in gray]
    curves, rots = [], []
    for k in ks:
        for t in range(0, len(frames) - k, step):
            (a, da), (b, db) = feats[t], feats[t + k]
            if da is None or db is None:
                continue
            m = bf.match(da, db)
            if len(m) < 50:
                continue
            p1 = np.array([a[x.queryIdx].pt for x in m]); p2 = np.array([b[x.trainIdx].pt for x in m])
            A0, ok1 = backproject(p1, inv[t], W, cx, cy, f_ref)
            B0, ok2 = backproject(p2, inv[t + k], W, cx, cy, f_ref)
            ok = ok1 & ok2
            if ok.sum() < 30:
                continue
            rot = rotation_deg(A0[ok], B0[ok])
            if rot < min_rot:
                continue
            c = []
            for f in fgrid:
                A, _ = backproject(p1[ok], inv[t], W, cx, cy, f)
                B, _ = backproject(p2[ok], inv[t + k], W, cx, cy, f)
                c.append(rigid_residual(A, B))
            c = np.array(c)
            if np.all(np.isfinite(c)) and c.min() > 0:
                curves.append(c / c.min())
                rots.append(rot)
    diag = {"pairs_used": len(curves), "median_rotation_deg": float(np.median(rots)) if rots else 0.0}
    if not curves:
        return None, fgrid, np.full(len(fgrid), np.nan), 0, diag
    curve = np.mean(curves, axis=0)
    i = int(np.argmin(curve))
    f_best = float(fgrid[i])
    if 0 < i < len(fgrid) - 1:
        y0, y1, y2 = curve[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            f_best = float(fgrid[i] + 0.5 * (y0 - y2) / den * (fgrid[1] - fgrid[0]))
    lo, hi = np.interp([0.75 * f_best, 1.25 * f_best], fgrid, curve)
    sharp = float(min(lo, hi) / curve.min() - 1)
    diag["sharpness"] = sharp
    diag["at_grid_edge"] = bool(i in (0, len(fgrid) - 1))
    if sharp < min_sharp or diag["at_grid_edge"]:
        return None, fgrid, curve, len(curves), diag
    return f_best, fgrid, curve, len(curves), diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="dp2-h")
    ap.add_argument("--setting", default="video")
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/p3_data"))
    ap.add_argument("--n", type=int, default=110)
    ap.add_argument("--min_rot", type=float, default=2.0, help="min camera rotation (deg) for a pair")
    ap.add_argument("--min_sharp", type=float, default=0.03, help="min curve rise at +-25%% of f")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for spec in a.clips:
        clip = load_clip(spec, a.data, a.n)
        W = clip["frames"].shape[2]
        z = np.load(os.path.join(a.raw, f"{a.model}_{clip['name']}_{a.setting}.npz"))
        depth, f_used = z["depth"].astype(np.float32), z["f"].astype(np.float32)
        inv = f_used[:, None, None] / (W * np.maximum(depth, 1e-6))  # focal-normalized inverse depth
        f_model = float(np.median(f_used))
        f_est, fgrid, curve, npairs, diag = estimate_focal(clip["frames"], inv, f_ref=f_model,
                                                           min_rot=a.min_rot, min_sharp=a.min_sharp)
        f_hat = f_model if f_est is None else f_est  # unobservable -> keep the model's focal
        fx_gt = float(clip["K"][0, 0])
        d_self = f_hat / (W * inv)
        res = {"model": a.model, "setting": a.setting, "clip": clip["name"], "fx_gt": fx_gt,
               "f_model": f_model, "f_selfcal": f_hat, "selfcal_accepted": f_est is not None,
               "pairs": npairs, "diag": diag,
               "metrics": {
                   "model_focal": clip_metrics(depth, clip["depth"], f_used, fx_gt, 0.1, clip["dmax"]),
                   "selfcal_focal": clip_metrics(d_self, clip["depth"], np.full(len(depth), f_hat), fx_gt, 0.1, clip["dmax"]),
                   "gt_focal": clip_metrics(fx_gt / (W * inv), clip["depth"], np.full(len(depth), fx_gt), fx_gt, 0.1, clip["dmax"]),
               },
               "curve": {f"{f:.0f}": (None if not np.isfinite(c) else round(float(c), 5)) for f, c in zip(fgrid, curve)}}
        json.dump(res, open(os.path.join(a.out, f"{a.model}_{a.setting}_{clip['name']}.json"), "w"), indent=1)
        m = res["metrics"]
        print(f"{a.model}/{a.setting} {clip['name']}: f_gt {fx_gt:.0f} | f_model {res['f_model']:.0f} "
              f"AbsRel {m['model_focal']['abs_rel']:.4f} d1 {m['model_focal']['delta1']:.3f} | "
              f"f_selfcal {f_hat:.0f} ({'ok' if f_est is not None else 'fallback'}, {diag}) AbsRel {m['selfcal_focal']['abs_rel']:.4f} d1 {m['selfcal_focal']['delta1']:.3f} | "
              f"gt AbsRel {m['gt_focal']['abs_rel']:.4f} d1 {m['gt_focal']['delta1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
