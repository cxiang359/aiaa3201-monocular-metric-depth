"""Post-hoc diagnostic for GeoAnchor check 3 (NOT pre-registered; see check3-report.md section 5).

Question: StructFocal under-estimates the needed focal by a factor that grows with the crop (about -2 / -9 / -14 % at
1.0 / 1.5 / 2.0x on ARKitScenes), and widening the vote range does not help because the votes themselves sit below the
truth. Is the bias in the estimator (plane fitting, pair filtering, weighting, KDE), or in the shape of the Depth Pro 2
inverse depth it is fed?

Test: run the identical StructFocal pipeline (range R3 = [1/3, 3] f0, span log 3, same f0 = DP2 median focal, same seed)
once on DP2 inverse depth and once on GT depth resampled to the same grid. If GT depth recovers f_gt, the estimator
is fine and DP2's geometry on cropped inputs is the source; if GT depth shows the same bias, the estimator is.
Also reports raw (unweighted) vote statistics to separate "votes are low" from "aggregation is low".

    python part3/geoanchor_checks/check3_diag_gtdepth.py
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check3_vote_range as c3  # noqa: E402

OUT = "results/figures/part3/geoanchor_checks/check3/check3_diag_gtdepth.json"


def struct_from(inv_like, f0, W, H, s, rng_seed=0):
    c3.e1_planes.RNG = np.random.default_rng(rng_seed)
    v, u = np.mgrid[0:inv_like.shape[1], 0:inv_like.shape[2]].astype(np.float64) * s
    cx, cy = (W - 1) / 2, (H - 1) / 2
    rows = []
    for x in inv_like:
        zz = f0 / (W * np.maximum(x.astype(np.float64), 1e-8))
        ok = np.isfinite(zz) & (x > 0) & (zz > 0.1) & (zz < 60)
        if ok.sum() < 500:
            continue
        P = np.stack([(u[ok] - cx) * zz[ok] / f0, (v[ok] - cy) * zz[ok] / f0, zz[ok]], 1)
        pl = c3.e1_planes.frame_planes(P, f0, f0)
        rows += c3.e1_planes.pairs_from_planes(pl, f0, [f0])
    lo, hi, span = c3.RANGES["R3"]
    vt = c3.votes_of(rows, f0, lo, hi)
    fs, info = c3.aggregate(vt, f0, span=span)
    raw = np.array([x["f"] / f0 for x in vt]) if vt else np.array([])
    w = np.array([x["w"] for x in vt]) if vt else np.array([])
    wmed = None
    if len(raw):
        o = np.argsort(raw)
        cw = np.cumsum(w[o])
        wmed = float(raw[o][np.searchsorted(cw, cw[-1] / 2)])
    return dict(ratio=None if fs is None else fs / f0, n_votes=info["n_votes"],
                raw_median=float(np.median(raw)) if len(raw) else None, raw_wmedian=wmed)


def run(job):
    c, p = job
    ds = c["dataset"]
    z = np.load(p)
    inv, fp, s, W, H = z["inv"], z["f"], int(z["stride"]), int(z["W"]), int(z["H"])
    f_gt = float(np.median([fr["K"][0] for fr in c["frames"]]))
    f0 = float(np.median(fp))
    fmap = {str(f["key"]): f for f in c["frames"]}
    ks = [str(k) for k in z["keys"]]
    g = c3.gt_depth(ds, c["name"], ks, s, c.get("vid"), c["frames"][0].get("crop"), [fmap[k] for k in ks],
                    c.get("sub", "arkit"))[:, :inv.shape[1], :inv.shape[2]].astype(np.float64)
    gv = (g > c3.DMIN[ds]) & (g < c3.DMAX[ds])
    inv_gt = np.where(gv, f0 / (W * np.where(gv, g, 1.0)), 0.0)  # so that zz == GT depth inside the pipeline
    return dict(clip=c["name"], dataset=ds, crop_factor=c.get("crop_factor", 1.0), need=f_gt / f0,
                dp2=struct_from(inv, f0, W, H, s), gt=struct_from(inv_gt, f0, W, H, s),
                gt_valid_frac=float(gv.mean()))


def main():
    jobs = [j for j in c3.jobs() if j[0]["dataset"] in ("arkit", "tum")]
    with Pool(5) as pool:
        res = pool.map(run, jobs)
    summ = {}
    for ds in ("arkit", "tum"):
        for cf in (1.0, 1.5, 2.0):
            R = [r for r in res if r["dataset"] == ds and r["crop_factor"] == cf]
            if not R:
                continue
            e = lambda src: [100 * (r[src]["ratio"] / r["need"] - 1) for r in R if r[src]["ratio"] is not None]
            rv = lambda src, k: [r[src][k] / r["need"] for r in R if r[src][k] is not None]
            summ[f"{ds}|{cf}"] = dict(
                clips=len(R), need_median=float(np.median([r["need"] for r in R])),
                **{f"{src}_err_median_pct": float(np.median(e(src))) for src in ("dp2", "gt")},
                **{f"{src}_n_with_estimate": len(e(src)) for src in ("dp2", "gt")},
                **{f"{src}_raw_median_over_need": float(np.median(rv(src, "raw_median"))) for src in ("dp2", "gt")},
                **{f"{src}_raw_wmedian_over_need": float(np.median(rv(src, "raw_wmedian"))) for src in ("dp2", "gt")})
    json.dump(dict(summary=summ, clips=res), open(OUT, "w"), indent=1, default=float)
    print(f"{'group':10s} n  need   err% DP2-depth  err% GT-depth   raw-med/need DP2 GT   w-med/need DP2 GT")
    for k, v in summ.items():
        print(f"{k:10s} {v['clips']:2d} {v['need_median']:.2f}   {v['dp2_err_median_pct']:7.1f}       "
              f"{v['gt_err_median_pct']:7.1f} ({v['gt_n_with_estimate']})     {v['dp2_raw_median_over_need']:.2f} "
              f"{v['gt_raw_median_over_need']:.2f}        {v['dp2_raw_wmedian_over_need']:.2f} "
              f"{v['gt_raw_wmedian_over_need']:.2f}")


if __name__ == "__main__":
    main()
