"""GeoAnchor check 3b (part3/geoanchor_checks/PREREG_0a.md): does GT depth stay unbiased under StructFocal once it
carries Depth Pro 2's own (zoom-independent) shape error?

Noise = Depth Pro 2's log inverse-depth residual against GT on the UN-zoomed (1.0x) frame, per-frame median removed,
mapped into each crop by pixel position (nearest neighbour). Noisy GT depth = GT * exp(-eps). Same StructFocal run as
check3_diag_gtdepth.py (range R3, seed 0, the clip's Depth Pro 2 video-mode f0) on three inputs: Depth Pro 2 inverse
depth, clean GT, noisy GT.

    cd ~/p3_gap && env/bin/python code/part3/geoanchor_checks/check3b_noisy_gt.py --out ~/p3_gap/geoanchor/check3b
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check3_vote_range as c3  # noqa: E402
from check3_diag_gtdepth import struct_from  # noqa: E402


def vid_of(c):
    return c.get("vid") or c["name"].split("_", 1)[1]


def load(job):
    c, p = job
    ds = c["dataset"]
    z = np.load(p)
    fmap = {str(f["key"]): f for f in c["frames"]}
    ks = [str(k) for k in z["keys"]]
    s = int(z["stride"])
    g = c3.gt_depth(ds, c["name"], ks, s, c.get("vid"), c["frames"][0].get("crop"), [fmap[k] for k in ks],
                    c.get("sub", "arkit"))[:, :z["inv"].shape[1], :z["inv"].shape[2]].astype(np.float64)
    crop = c["frames"][0].get("crop") or [0, 0, int(z["W"]), int(z["H"])]
    return dict(inv=z["inv"].astype(np.float64), f=z["f"], s=s, W=int(z["W"]), H=int(z["H"]), keys=ks, g=g,
                crop=crop, fmap=fmap)


def run(args):
    job, ref_job = args
    c = job[0]
    ds = c["dataset"]
    A, R = load(job), load(ref_job)
    lo, hi = c3.DMIN[ds], c3.DMAX[ds]
    # 1.0x residual per reference frame
    rv = (R["g"] > lo) & (R["g"] < hi) & (R["inv"] > 0) & np.isfinite(R["inv"])
    eps = np.full(R["inv"].shape, np.nan)
    eps[rv] = np.log(R["inv"][rv]) + np.log(R["g"][rv])
    for t in range(len(eps)):
        if np.isfinite(eps[t]).any():
            eps[t] -= np.nanmedian(eps[t])
    ridx = {k: i for i, k in enumerate(R["keys"])}
    # map the crop's grid back into the reference grid
    h, w = A["g"].shape[1:]
    x0, y0 = A["crop"][:2]
    rx0, ry0 = R["crop"][:2]
    yy = (y0 + np.arange(h) * A["s"] - ry0) / R["s"]
    xx = (x0 + np.arange(w) * A["s"] - rx0) / R["s"]
    iy = np.clip(np.round(yy).astype(int), 0, R["g"].shape[1] - 1)
    ix = np.clip(np.round(xx).astype(int), 0, R["g"].shape[2] - 1)
    gv = (A["g"] > lo) & (A["g"] < hi)
    noisy = np.zeros_like(A["g"])
    used = []
    for t, k in enumerate(A["keys"]):
        e = eps[ridx[k]][np.ix_(iy, ix)]
        ok = gv[t] & np.isfinite(e)
        noisy[t][ok] = A["g"][t][ok] * np.exp(-e[ok])
        used.append(e[ok])
    used = np.concatenate(used) if used else np.array([])
    f0 = float(np.median(A["f"]))
    f_gt = float(np.median([A["fmap"][k]["K"][0] for k in A["keys"]]))
    W, H, s = A["W"], A["H"], A["s"]

    def inv_from_depth(d, valid):
        return np.where(valid, f0 / (W * np.where(valid, d, 1.0)), 0.0)

    nv = noisy > 0
    out = dict(clip=c["name"], dataset=ds, crop_factor=c.get("crop_factor", 1.0), need=f_gt / f0,
               eps_abs_median=float(np.median(np.abs(used))) if len(used) else None,
               eps_abs_p90=float(np.percentile(np.abs(used), 90)) if len(used) else None,
               noisy_valid_frac=float(nv.mean()), gt_valid_frac=float(gv.mean()),
               dp2=struct_from(A["inv"], f0, W, H, s), gt=struct_from(inv_from_depth(A["g"], gv), f0, W, H, s),
               noisy=struct_from(inv_from_depth(noisy, nv), f0, W, H, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/p3_gap/geoanchor/check3b"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [j for j in c3.jobs() if j[0]["dataset"] in ("arkit", "tum")]
    ref = {(j[0]["dataset"], vid_of(j[0])): j for j in jobs if j[0].get("crop_factor", 1.0) == 1.0}
    pairs = [(j, ref[(j[0]["dataset"], vid_of(j[0]))]) for j in jobs]
    with Pool(a.workers) as p:
        res = p.map(run, pairs)
    summ = {}
    for ds in ("arkit", "tum"):
        for cf in (1.0, 1.5, 2.0):
            Rr = [r for r in res if r["dataset"] == ds and r["crop_factor"] == cf]
            if not Rr:
                continue
            e = {src: [100 * (r[src]["ratio"] / r["need"] - 1) for r in Rr if r[src]["ratio"] is not None]
                 for src in ("dp2", "gt", "noisy")}
            summ[f"{ds}|{cf}"] = dict(clips=len(Rr), need_median=float(np.median([r["need"] for r in Rr])),
                                      **{f"{k}_err_median_pct": float(np.median(v)) if v else None for k, v in e.items()},
                                      **{f"{k}_n": len(v) for k, v in e.items()},
                                      eps_abs_median=float(np.median([r["eps_abs_median"] for r in Rr])),
                                      eps_abs_p90=float(np.median([r["eps_abs_p90"] for r in Rr])))
    a2 = summ["arkit|2.0"]
    crit_a = a2["noisy_err_median_pct"] >= -5.0
    crit_b = abs(a2["noisy_err_median_pct"]) <= 0.4 * abs(a2["dp2_err_median_pct"])
    verdict = dict(crit_a=bool(crit_a), crit_b=bool(crit_b), passed=bool(crit_a and crit_b))
    json.dump(dict(summary=summ, verdict=verdict, clips=res), open(f"{a.out}/check3b.json", "w"), indent=1,
              default=float)
    print(f"{'group':10s} n  need   err% DP2   clean GT   noisy GT   |eps| med / p90")
    for k, v in summ.items():
        print(f"{k:10s} {v['clips']:2d} {v['need_median']:.2f}  {v['dp2_err_median_pct']:7.1f}  "
              f"{v['gt_err_median_pct']:7.1f}   {v['noisy_err_median_pct']:7.1f} ({v['noisy_n']})   "
              f"{v['eps_abs_median']:.3f} / {v['eps_abs_p90']:.3f}")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
