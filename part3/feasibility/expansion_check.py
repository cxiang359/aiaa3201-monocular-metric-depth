"""Feasibility check for candidate C1 ("motion -> depth"): does optical expansion from 2D flow
predict the GT depth ratio between frames?  And is the camera speed smooth enough for a
constant-velocity (tracking-style) prior?  Uses Bonn RGB-D (GT depth + GT pose); no network needed.

Optical expansion (Yang & Ramanan, CVPR 2020): a small patch that moves from depth Z_t to Z_{t+k}
changes its image area by (Z_t / Z_{t+k})^2, so  log(Z_{t+k}/Z_t) ~= -0.5 * log det(I + J_flow).

    python part3/feasibility/expansion_check.py ~/p3_data/bonn_trim/rgbd_bonn_balloon2 --k 1 3
"""
import argparse
import json
import os

import cv2
import numpy as np


def read_list(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        rows.append(line.split())
    return rows


def associate(rgb, depth, tol=0.02):
    dt = np.array([float(r[0]) for r in depth])
    out = []
    for r in rgb:
        i = int(np.argmin(np.abs(dt - float(r[0]))))
        if abs(dt[i] - float(r[0])) < tol:
            out.append((float(r[0]), r[1], depth[i][1]))
    return out


def log_expansion(flow, sigma):
    """-0.5 * log det(I + grad flow), gradients smoothed with a Gaussian of width sigma (px)."""
    fx = cv2.GaussianBlur(flow[..., 0], (0, 0), sigma)
    fy = cv2.GaussianBlur(flow[..., 1], (0, 0), sigma)
    ux, uy = np.gradient(fx, axis=1), np.gradient(fx, axis=0)
    vx, vy = np.gradient(fy, axis=1), np.gradient(fy, axis=0)
    det = (1 + ux) * (1 + vy) - uy * vx
    out = np.full(det.shape, np.nan, np.float32)
    ok = det > 0.2
    out[ok] = -0.5 * np.log(det[ok])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--sigma", type=float, default=6.0)
    ap.add_argument("--n", type=int, default=110)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    frames = associate(read_list(os.path.join(a.seq, "rgb.txt")), read_list(os.path.join(a.seq, "depth.txt")))[: a.n]
    gray = [cv2.imread(os.path.join(a.seq, f[1]), cv2.IMREAD_GRAYSCALE) for f in frames]
    depth = [cv2.imread(os.path.join(a.seq, f[2]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0 for f in frames]
    H, W = gray[0].shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    res = {"seq": os.path.basename(a.seq.rstrip("/")), "frames": len(frames)}
    for k in a.k:
        px_gt, px_ex = [], []
        fr_gt, fr_ex = [], []
        for t in range(len(frames) - k):
            flow = cv2.calcOpticalFlowFarneback(gray[t], gray[t + k], None, 0.5, 4, 21, 5, 7, 1.5, 0)
            back = cv2.calcOpticalFlowFarneback(gray[t + k], gray[t], None, 0.5, 4, 21, 5, 7, 1.5, 0)
            mx, my = xx + flow[..., 0], yy + flow[..., 1]
            z1 = cv2.remap(depth[t + k], mx, my, cv2.INTER_NEAREST, borderValue=0)
            bx = cv2.remap(back[..., 0], mx, my, cv2.INTER_LINEAR)
            by = cv2.remap(back[..., 1], mx, my, cv2.INTER_LINEAR)
            fb = np.hypot(flow[..., 0] + bx, flow[..., 1] + by)
            ex = log_expansion(flow, a.sigma)
            z0 = depth[t]
            v = (z0 > 0.1) & (z0 < 10) & (z1 > 0.1) & (z1 < 10) & (fb < 1.0) & np.isfinite(ex)
            v &= (mx > 2) & (mx < W - 3) & (my > 2) & (my < H - 3)
            if v.sum() < 2000:
                continue
            g = np.log(z1[v] / z0[v])
            e = ex[v]
            idx = np.random.default_rng(t).choice(len(g), min(3000, len(g)), replace=False)
            px_gt.append(g[idx]); px_ex.append(e[idx])
            fr_gt.append(np.median(g)); fr_ex.append(np.median(e))
        pg, pe = np.concatenate(px_gt), np.concatenate(px_ex)
        fg, fe = np.array(fr_gt), np.array(fr_ex)
        res[f"k{k}"] = {
            "pairs": len(fg),
            # pixel level: does local expansion track local depth change?
            "pixel_corr": float(np.corrcoef(pg, pe)[0, 1]),
            "pixel_mae_expansion": float(np.mean(np.abs(pg - pe))),
            "pixel_mae_zero": float(np.mean(np.abs(pg))),
            # frame level (what flicker correction needs): median log depth change per pair
            "frame_corr": float(np.corrcoef(fg, fe)[0, 1]),
            "frame_mae_expansion_pct": float(100 * np.mean(np.abs(fg - fe))),
            "frame_mae_zero_pct": float(100 * np.mean(np.abs(fg))),
            "frame_gt_std_pct": float(100 * np.std(fg)),
        }

    # constant-velocity prior: how smooth is the GT camera speed?
    gt = np.array([[float(x) for x in r] for r in read_list(os.path.join(a.seq, "groundtruth.txt"))])
    ts = np.array([f[0] for f in frames])
    gt = gt[(gt[:, 0] >= ts[0] - 0.05) & (gt[:, 0] <= ts[-1] + 0.05)]
    vel = np.diff(gt[:, 1:4], axis=0) / np.diff(gt[:, 0])[:, None]
    spd = np.linalg.norm(vel, axis=1)
    acc = np.linalg.norm(np.diff(vel, axis=0), axis=1)
    res["camera"] = {"mean_speed_m_s": float(spd.mean()),
                     "mean_frame_to_frame_velocity_change_rel": float(acc.mean() / max(spd.mean(), 1e-6))}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
