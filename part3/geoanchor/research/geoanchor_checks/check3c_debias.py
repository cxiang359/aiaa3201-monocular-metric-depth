"""GeoAnchor check 3c (part3/geoanchor_checks/PREREG_0a.md): training-free de-biased StructFocal, f = f0 * r^(1/gamma).

Structural focal = the frozen R0 result of check 3 (check3.json, identical to the E3v setting). gamma is fitted by
two-fold cross-validation over the 17 ARKitScenes dev scenes (sorted ids, alternating): on one fold's 1.5x / 2x clips
with f_gt / f0 >= 1.3, gamma = median(log r / log(f_gt / f0)); applied to the other fold. TUM / ETH3D use gamma from
all 17 scenes. Primary gate: raw r >= 1.15 (same adoptions as R0, only the adopted focal changes). Secondary gate:
r^(1/gamma) >= 1.15 (report only).

    cd ~/p3_gap && env/bin/python code/part3/geoanchor_checks/check3c_debias.py \
        --check3 ~/p3_gap/geoanchor/check3/check3.json --out ~/p3_gap/geoanchor/check3c
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check3_vote_range as c3  # noqa: E402

TAU = 1.15


def fit_gamma(rows):
    v = [math.log(r["settings"]["R0"]["f_struct"] / r["f0"]) / math.log(r["need_ratio"]) for r in rows
         if r["crop_factor"] in (1.5, 2.0) and r["need_ratio"] >= 1.3 and r["settings"]["R0"]["f_struct"]]
    return float(np.median(v)), len(v)


def scene(r):
    return r["clip"].split("_", 1)[1]


def depth_eval(args):
    job, fs = args
    c, p = job
    ds = c["dataset"]
    z = np.load(p)
    inv, s, W = z["inv"], int(z["stride"]), int(z["W"])
    fmap = {str(f["key"]): f for f in c["frames"]}
    ks = [str(k) for k in z["keys"]]
    g = c3.gt_depth(ds, c["name"], ks, s, c.get("vid"), c["frames"][0].get("crop"), [fmap[k] for k in ks],
                    c.get("sub", "arkit"))[:, :inv.shape[1], :inv.shape[2]]
    return c["name"], {k: c3.depth_metrics(f / (W * np.maximum(inv, 1e-8)), g, c3.DMIN[ds], c3.DMAX[ds])
                       for k, f in fs.items()}


def mean(rows, fn):
    return {q: float(np.mean([fn(r)[q] for r in rows])) for q in ("abs_rel", "delta1", "rmse")}


def r3(d):
    return {k: round(v, 3) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check3", default=os.path.expanduser("~/p3_gap/geoanchor/check3/check3.json"))
    ap.add_argument("--out", default=os.path.expanduser("~/p3_gap/geoanchor/check3c"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = json.load(open(a.check3))
    clips = d["clips"]
    ark = [r for r in clips if r["dataset"] == "arkit"]
    scenes = sorted({scene(r) for r in ark})
    fold = {s: i % 2 for i, s in enumerate(scenes)}
    gam = {}
    for k in (0, 1):
        gam[k] = fit_gamma([r for r in ark if fold[scene(r)] == k])
    gam_all = fit_gamma(ark)
    for r in clips:
        if r["dataset"] == "arkit":
            g = gam[1 - fold[scene(r)]][0]  # fitted on the other fold
        else:
            g = gam_all[0]
        R0 = r["settings"]["R0"]
        r["gamma"] = g
        r["r"] = None if R0["f_struct"] is None else R0["f_struct"] / r["f0"]
        r["f_debiased"] = None if r["r"] is None else r["f0"] * r["r"] ** (1 / g)
        r["adopt_primary"] = r["r"] is not None and r["r"] >= TAU
        r["adopt_secondary"] = r["r"] is not None and r["r"] ** (1 / g) >= TAU
    # depth metrics at the de-biased focal for every clip either gate would adopt
    need = [r for r in clips if r["adopt_primary"] or r["adopt_secondary"]]
    jobs = {j[0]["name"]: j for j in c3.jobs()}
    with Pool(a.workers) as p:
        out = dict(p.map(depth_eval, [(jobs[r["clip"]], dict(debiased=r["f_debiased"])) for r in need]))
    for r in clips:
        m = out.get(r["clip"], {}).get("debiased")
        r["gated_primary"] = m if r["adopt_primary"] else r["dp2"]
        r["gated_secondary"] = m if r["adopt_secondary"] else r["dp2"]
        r["err_debiased_pct"] = None if r["f_debiased"] is None else 100 * (r["f_debiased"] / r["f_gt"] - 1)
    groups = {}
    for ds in ("arkit", "tum", "eth3d"):
        for cf in (1.0, 1.5, 2.0):
            Rr = [r for r in clips if r["dataset"] == ds and r["crop_factor"] == cf]
            if not Rr:
                continue
            es = [r["err_debiased_pct"] for r in Rr if r["err_debiased_pct"] is not None]
            e0 = [r["settings"]["R0"]["err_struct_pct"] for r in Rr if r["settings"]["R0"]["err_struct_pct"] is not None]
            groups[f"{ds}|{cf}"] = dict(
                clips=len(Rr), dp2=mean(Rr, lambda r: r["dp2"]), R0=mean(Rr, lambda r: r["settings"]["R0"]["gated"]),
                debiased=mean(Rr, lambda r: r["gated_primary"]), debiased_secondary=mean(Rr, lambda r: r["gated_secondary"]),
                gt_focal=mean(Rr, lambda r: r["gt_focal"]),
                adopted_primary=int(sum(r["adopt_primary"] for r in Rr)),
                adopted_secondary=int(sum(r["adopt_secondary"] for r in Rr)),
                err_R0_median_pct=float(np.median(e0)) if e0 else None,
                err_debiased_median_pct=float(np.median(es)) if es else None,
                abs_err_R0_median_pct=float(np.median(np.abs(e0))) if e0 else None,
                abs_err_debiased_median_pct=float(np.median(np.abs(es))) if es else None)
    a2 = groups["arkit|2.0"]
    crit_a = a2["debiased"]["abs_rel"] <= 0.9 * a2["R0"]["abs_rel"]
    worse = []
    for k, gs in groups.items():
        if k == "arkit|2.0":
            continue
        g0, g1 = r3(gs["R0"]), r3(gs["debiased"])
        if not (g1["abs_rel"] <= g0["abs_rel"] and g1["delta1"] >= g0["delta1"] and g1["rmse"] <= g0["rmse"]):
            worse.append(k)
    crit_b = not worse
    # single-frame proxy (ARKitScenes 1.0x): false adoptions under the secondary gate
    sf = {}
    for r in clips:
        if r["dataset"] == "arkit" and r["crop_factor"] == 1.0:
            for x in r["settings"]["R0"]["single_frame_ratios"]:
                if x is None:
                    continue
                sf.setdefault("frames", 0)
                sf["frames"] = sf["frames"] + 1
                sf["raw_ge_tau"] = sf.get("raw_ge_tau", 0) + int(x >= TAU)
                sf["debiased_ge_tau"] = sf.get("debiased_ge_tau", 0) + int(x ** (1 / r["gamma"]) >= TAU)
    verdict = dict(gamma_fold0=gam[0], gamma_fold1=gam[1], gamma_all=gam_all, crit_a=bool(crit_a),
                   crit_b=bool(crit_b), groups_worse=worse, passed=bool(crit_a and crit_b), single_frame=sf)
    json.dump(dict(groups=groups, verdict=verdict,
                   clips=[{k: v for k, v in r.items() if k not in ("settings",)} for r in clips]),
              open(f"{a.out}/check3c.json", "w"), indent=1, default=float)
    print(f"{'group':11s} n  DP2    R0 gated (adopt)  debiased (adopt)  2nd gate (adopt)  GT-focal  err% R0 -> debiased")
    for k, gs in groups.items():
        print(f"{k:11s} {gs['clips']:2d} {gs['dp2']['abs_rel']:.3f}  {gs['R0']['abs_rel']:.4f} ({gs['adopted_primary']:2d})"
              f"     {gs['debiased']['abs_rel']:.4f} ({gs['adopted_primary']:2d})    "
              f"{gs['debiased_secondary']['abs_rel']:.4f} ({gs['adopted_secondary']:2d})    {gs['gt_focal']['abs_rel']:.3f}"
              f"    {gs['err_R0_median_pct']:.1f} -> {gs['err_debiased_median_pct']:.1f}")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
