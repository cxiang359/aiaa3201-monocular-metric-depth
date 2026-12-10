"""Fallback thresholds (kappa, sigma_max) on the dev split only, separately for single images and videos.

Rule (frozen in PREREG_stage1.md): among grid points whose dev 1.0x "worse" rate (|err| > |err_DP2| + log 1.01,
focal level) is <= 2 % and whose mean |log focal error| is not worse than Depth Pro 2 in any (dataset, zoom) group,
take the one with the lowest mean |log focal error| over all dev samples of that regime. If none qualifies,
kappa = inf (never adopt = Depth Pro 2).

    env/bin/python code/part3/geoanchor/calibrate.py --run min_s0
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RUNS, STORE  # noqa: E402
from train import build_model, predict, select_features  # noqa: E402

KAPPAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
WORSE_TOL, MAX_WORSE = math.log(1.01), 0.02


def load_run(run, dev="cpu"):
    ck = torch.load(f"{RUNS}/{run}/best.pt", weights_only=False, map_location=dev)
    m = build_model(ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.to(dev).eval(), ck["cfg"]


def run_split(model, cfg, split, dev="cpu"):
    sfx = cfg["data"].get("store_suffix", "") if split == "dev" else ""
    d = select_features(torch.load(f"{STORE}/{split}{sfx}.pt", weights_only=False), cfg)
    delta, sigma = predict(model, d, dev)
    return d, delta.numpy().astype(np.float64), sigma.numpy().astype(np.float64)


def evaluate_grid(delta, sigma, y, groups, unit):
    err0 = np.abs(y)
    res = []
    for k in KAPPAS:
        for smax in sorted(set(np.quantile(sigma, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist() + [np.inf])):
            adopt = (np.abs(delta) > k * sigma) & (sigma < smax)
            err = np.where(adopt, np.abs(delta - y), err0)
            worse = float(np.mean(err[unit] > err0[unit] + WORSE_TOL)) if unit.any() else 0.0
            grp_ok = all(err[g].mean() <= err0[g].mean() + 1e-12 for g in groups.values())
            res.append(dict(kappa=k, sigma_max=smax, mean_err=float(err.mean()), worse_unit=worse, groups_ok=grp_ok,
                            adopted=float(adopt.mean())))
    ok = [r for r in res if r["worse_unit"] <= MAX_WORSE and r["groups_ok"]]
    best = min(ok, key=lambda r: (r["mean_err"], -r["kappa"])) if ok else dict(kappa=math.inf, sigma_max=0.0)
    return best, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    model, cfg = load_run(a.run)
    d, delta, sigma = run_split(model, cfg, "dev")
    y = d["y"].numpy().astype(np.float64)
    meta = d["meta"]
    calib = {}
    short = any(m["kind"] == "short" for m in meta)
    regimes = [("single", lambda m: m["T"] == 1)]
    if short:  # stage 1b: 2-3 frame clips get their own thresholds
        regimes += [("short", lambda m: 2 <= m["T"] <= 3), ("video", lambda m: m["T"] > 3)]
    else:
        regimes += [("video", lambda m: m["T"] > 1)]
    for reg, sel in regimes:
        k = np.array([sel(m) for m in meta])
        mm = [m for m, s in zip(meta, k) if s]
        groups = {}
        for i, m in enumerate(mm):
            groups.setdefault((m["dataset"], m["crop_factor"]), []).append(i)
        groups = {g: np.array(v) for g, v in groups.items()}
        unit = np.array([m["crop_factor"] == 1.0 for m in mm])
        best, grid = evaluate_grid(delta[k], sigma[k], y[k], groups, unit)
        calib[reg] = dict(kappa=best["kappa"], sigma_max=best["sigma_max"], n=int(k.sum()),
                          dev_mean_err=best.get("mean_err"), dev_mean_err_dp2=float(np.abs(y[k]).mean()),
                          dev_worse_unit=best.get("worse_unit"), dev_adopted=best.get("adopted"))
        json.dump(grid, open(f"{RUNS}/{a.run}/calib_grid_{reg}.json", "w"), indent=1, default=float)
        print(f"{reg}: n={k.sum()} kappa={best['kappa']} sigma_max={best['sigma_max']:.4f} "
              f"dev mean |err| {100 * best.get('mean_err', float('nan')):.2f}% (DP2 {100 * np.abs(y[k]).mean():.2f}%) "
              f"worse(1.0x) {100 * best.get('worse_unit', float('nan')):.1f}% adopted {100 * best.get('adopted', 0):.0f}%")
    json.dump(calib, open(f"{RUNS}/{a.run}/calib.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
