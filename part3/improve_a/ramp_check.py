"""Improvement A: does the correction keep a real, slow depth change? (ramp-retention check)

DA V2 output u_t is multiplied by a known scale ramp r_t (uniform over the image, like a camera that
approaches the scene), the A1/A2 fit of run_a.py is repeated on the modified input, and A3 is fused on top.
Retained share = slope of the per-frame median log(y_ramp / y_ref) against log r_t (both time-centred),
where y_ref is the same variant on the unmodified input. 1.0 = the change survives, 0.0 = it is removed
as if it were flicker. Generalises report/peer_review_checks/q1_highpass.py (which only covered A2).

    python part3/improve_a/ramp_check.py --configs "shift,0" "noshift,0" "noshift,5" "noshift,9" "noshift,15"
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from run_a import apply_field, build_pairs, fuse, highpass, solve_field  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=["shift,0", "noshift,0", "noshift,5", "noshift,9", "noshift,15"],
                   help="'shift|noshift,W' pairs")
    p.add_argument("--grid", type=int, nargs=2, default=[6, 10])
    p.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    p.add_argument("--w_max", type=float, default=0.5)
    p.add_argument("--out", default="results/figures/part3/improve_a/ramp_check.json")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rgb = C.load_frames()
    n, h, w, _ = rgb.shape
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]).astype(np.float32)
    lo, hi = C.norm_range(C.DA2_KEY)
    u0 = (C.load_depth(C.DA2_RAW) - lo) / (hi - lo)
    fw, bw = C.farneback_cached(rgb)
    xx, yy, _, _, OK = C.geometry(fw, bw)
    fg = C.fg_masks(u0)
    t = np.arange(n)
    ramps = {"none": np.zeros(n),
             "slow +15% over 70 frames": np.log(1.15) * t / (n - 1),
             "fast +15% within frames 30-39": np.log(1.15) * np.clip((t - 30) / 9, 0, 1)}

    def fit(u, fit_shift):
        torch.manual_seed(0)
        pairs = build_pairs(u, fg, fw, OK, xx, yy, args.ks, 4000, np.random.default_rng(0))
        G, beta, _ = solve_field(pairs, n, h, w, *args.grid, 1.0, 1.0, 1500, 0.01, dev, fit_shift=fit_shift)
        return G, beta

    def variants(u, G, beta, W):
        y2 = apply_field(u, *highpass(G, beta, W), dev)[0]
        return {"A2": y2, "A3": fuse(y2, fw, bw, gray, args.w_max)[0]}

    def retained(y, ref, r):
        obs = np.array([np.median(np.log(np.maximum(y[i][fg[i]], 1e-4) / np.maximum(ref[i][fg[i]], 1e-4)))
                        for i in range(n)])
        obs, inj = obs - obs.mean(), r - r.mean()
        return float(np.dot(obs, inj) / np.dot(inj, inj))

    out = {}
    fits = {}
    for cfg in args.configs:
        mode, W = cfg.split(",")
        fit_shift, W = mode == "shift", int(W)
        for rname, r in ramps.items():
            key = (fit_shift, rname)
            if key not in fits:
                fits[key] = fit(u0 * np.exp(r)[:, None, None], fit_shift)
        ref = variants(u0, *fits[(fit_shift, "none")], W)
        for rname, r in ramps.items():
            if rname == "none":
                continue
            ys = variants(u0 * np.exp(r)[:, None, None], *fits[(fit_shift, rname)], W)
            for m, y in ys.items():
                out[f"{m} | {mode} W={W} | {rname}"] = retained(y, ref[m], r)
                print(f"{m} | {mode} W={W} | {rname} | retained {out[f'{m} | {mode} W={W} | {rname}']:.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
