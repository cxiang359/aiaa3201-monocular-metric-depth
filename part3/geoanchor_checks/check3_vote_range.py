"""GeoAnchor check 3 (part3/geoanchor_checks/PREREG.md): StructFocal with the vote range widened from
[0.5, 2] f0 (KDE span +-0.7) to [1/3, 3] f0 (span +-log 3), no training, on the dev set only.

Same inputs and depth evaluation as E3v (Depth Pro 2 video-mode cache, e0_struct.py GT / ranges / metrics). The plane
pairs of a clip are computed once (seed 0) and both ranges are applied to the same pairs, so the two settings differ
only in the range. Gate tau = 1.15 (one-sided), as frozen in E2. Secondary: every ARKitScenes 1.0x frame aggregated
on its own (single-image proxy), counting r >= 1.15 (false adoptions on normal frames).

    python part3/geoanchor_checks/check3_vote_range.py --out results/figures/part3/geoanchor_checks/check3
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "structfocal"))
import e1_planes  # noqa: E402
from e0_struct import DMAX, DMIN, depth_metrics, gt_depth  # noqa: E402
from structfocal import aggregate  # noqa: E402

DATA = os.path.expanduser("~/p3_data")
RAW, PACK = f"{DATA}/e0_raw", f"{DATA}/e0_pack"
TAG = "depthpro2-h-video"
TAU = 1.15
RANGES = dict(R0=(0.5, 2.0, 0.7), R3=(1 / 3, 3.0, math.log(3)))
MIN_SENS = 20.0


def jobs():
    out = []
    for m in ("manifest.json", "manifest_e3.json", "manifest_e3b.json"):
        for c in json.load(open(f"{PACK}/{m}")):
            p = f"{RAW}/{TAG}_{c['name']}.npz"
            if os.path.exists(p) and not (m == "manifest.json" and c["dataset"] != "arkit"):
                out.append((c, p))
    return out


def votes_of(rows, f0, lo, hi):
    return [dict(f=r["f"], w=r["sens"] ** 2 * np.sqrt(r["frac"][0] * r["frac"][1]) / 1e4) for r in rows
            if r["f"] is not None and r["sens"] is not None and r["sens"] >= MIN_SENS
            and r["ang_f0"][str(f0)] >= 60 and lo * f0 <= r["f"] <= hi * f0]


def run(job):
    c, p = job
    ds = c["dataset"]
    z = np.load(p)
    inv, fp, s, W, H = z["inv"], z["f"], int(z["stride"]), int(z["W"]), int(z["H"])
    f_gt = float(np.median([fr["K"][0] for fr in c["frames"]]))
    f0 = float(np.median(fp))
    e1_planes.RNG = np.random.default_rng(0)
    v, u = np.mgrid[0:inv.shape[1], 0:inv.shape[2]].astype(np.float64) * s
    cx, cy = (W - 1) / 2, (H - 1) / 2
    per_frame = []
    for x in inv:  # identical to e0_struct.struct_focal, but keeps the pairs of each frame
        zz = f0 / (W * np.maximum(x.astype(np.float64), 1e-8))
        ok = np.isfinite(zz) & (x > 0) & (zz > 0.1) & (zz < 60)
        P = np.stack([(u[ok] - cx) * zz[ok] / f0, (v[ok] - cy) * zz[ok] / f0, zz[ok]], 1)
        pl = e1_planes.frame_planes(P, f0, f0)
        per_frame.append(e1_planes.pairs_from_planes(pl, f0, [f0]))
    rows = [r for fr in per_frame for r in fr]
    row = dict(clip=c["name"], dataset=ds, crop_factor=c.get("crop_factor", 1.0), frames=len(fp), f_gt=f_gt, f0=f0,
               need_ratio=f_gt / f0, err_dp2_pct=100 * (f0 / f_gt - 1), settings={})
    fmap = {str(f["key"]): f for f in c["frames"]}
    ks = [str(k) for k in z["keys"]]
    g = gt_depth(ds, c["name"], ks, s, c.get("vid"), c["frames"][0].get("crop"), [fmap[k] for k in ks],
                 c.get("sub", "arkit"))[:, :inv.shape[1], :inv.shape[2]]
    depth = lambda f: depth_metrics(f / (W * np.maximum(inv, 1e-8)), g, DMIN[ds], DMAX[ds])
    row["dp2"] = depth(fp[:, None, None])
    row["gt_focal"] = depth(f_gt)
    for name, (lo, hi, span) in RANGES.items():
        vt = votes_of(rows, f0, lo, hi)
        fs, info = aggregate(vt, f0, span=span)
        adopt = fs is not None and fs / f0 >= TAU
        st = dict(f_struct=fs, n_votes=info["n_votes"], err_struct_pct=None if fs is None else 100 * (fs / f_gt - 1),
                  adopted=bool(adopt), gated=depth(fs) if adopt else row["dp2"],
                  ungated=depth(fs) if fs is not None else row["dp2"])
        if ds == "arkit" and row["crop_factor"] == 1.0:  # single-frame proxy
            fr_r = []
            for pf in per_frame:
                ff, _ = aggregate(votes_of(pf, f0, lo, hi), f0, span=span)
                fr_r.append(None if ff is None else ff / f0)
            st["single_frame_ratios"] = fr_r
        row["settings"][name] = st
    return row


def mean(rows, fn):
    return {q: float(np.mean([fn(r)[q] for r in rows])) for q in ("abs_rel", "delta1", "rmse")}


def r3(d):
    return {k: round(v, 3) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/part3/geoanchor_checks/check3")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as p:
        res = p.map(run, jobs())
    groups = {}
    for ds in ("arkit", "tum", "eth3d"):
        for cf in (1.0, 1.5, 2.0):
            R = [r for r in res if r["dataset"] == ds and r["crop_factor"] == cf]
            if not R:
                continue
            gsum = dict(clips=len(R), need_ratio_median=float(np.median([r["need_ratio"] for r in R])),
                        need_ratio_gt2=int(sum(r["need_ratio"] > 2 for r in R)), dp2=mean(R, lambda r: r["dp2"]),
                        gt_focal=mean(R, lambda r: r["gt_focal"]))
            for k in RANGES:
                es = [r["settings"][k]["err_struct_pct"] for r in R if r["settings"][k]["err_struct_pct"] is not None]
                gsum[k] = dict(gated=mean(R, lambda r: r["settings"][k]["gated"]),
                               ungated=mean(R, lambda r: r["settings"][k]["ungated"]),
                               adopted=int(sum(r["settings"][k]["adopted"] for r in R)),
                               err_struct_median_pct=float(np.median(es)) if es else None,
                               abs_err_struct_median_pct=float(np.median(np.abs(es))) if es else None)
            groups[f"{ds}|{cf}"] = gsum
    a2 = groups["arkit|2.0"]
    crit_a = a2["R3"]["gated"]["abs_rel"] <= 0.9 * a2["R0"]["gated"]["abs_rel"]
    worse = []
    for k, gsum in groups.items():
        if k == "arkit|2.0":
            continue
        g0, g3 = r3(gsum["R0"]["gated"]), r3(gsum["R3"]["gated"])
        if not (g3["abs_rel"] <= g0["abs_rel"] and g3["delta1"] >= g0["delta1"] and g3["rmse"] <= g0["rmse"]):
            worse.append(k)
    crit_b = not worse
    sf = {}
    for k in RANGES:
        rr = [x for r in res if r["dataset"] == "arkit" and r["crop_factor"] == 1.0
              for x in r["settings"][k]["single_frame_ratios"]]
        sf[k] = dict(frames=len(rr), with_votes=int(sum(x is not None for x in rr)),
                     false_adoptions=int(sum(x is not None and x >= TAU for x in rr)))
    crit_c = sf["R3"]["false_adoptions"] <= math.ceil(1.2 * sf["R0"]["false_adoptions"])
    verdict = dict(crit_a=bool(crit_a), crit_b=bool(crit_b), groups_worse=worse, crit_c=bool(crit_c),
                   passed=bool(crit_a and crit_b and crit_c))
    json.dump(dict(ranges={k: list(v) for k, v in RANGES.items()}, tau=TAU, groups=groups, single_frame=sf,
                   verdict=verdict, clips=res), open(f"{a.out}/check3.json", "w"), indent=1, default=float)
    print(f"{'group':12s} n need>2  DP2     R0 gated (adopt)   R3 gated (adopt)   GT-focal   |err| R0 / R3")
    for k, gs in groups.items():
        print(f"{k:12s} {gs['clips']:2d} {gs['need_ratio_gt2']:3d}   {gs['dp2']['abs_rel']:.3f}   "
              f"{gs['R0']['gated']['abs_rel']:.3f} ({gs['R0']['adopted']:2d})       {gs['R3']['gated']['abs_rel']:.3f} "
              f"({gs['R3']['adopted']:2d})       {gs['gt_focal']['abs_rel']:.3f}     "
              f"{gs['R0']['abs_err_struct_median_pct']} / {gs['R3']['abs_err_struct_median_pct']}")
    print("single-frame:", sf)
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
