"""Evaluate GeoAnchor and the baselines on a split's full clips; write per-clip rows, group tables and the
pre-registered verdicts (PREREG_stage1.md).

Methods (one focal per clip; depth = f / (W inv) with Depth Pro 2's frozen inverse depth):
  dp2      Depth Pro 2's own focal (video-mode clip focal; single-image focal on NYU)
  r0       StructFocal + frozen one-sided gate r >= 1.15 (E2 / E7 "Ours")
  debias   check 3c: f0 r^(1/gamma) when r >= 1.15; gamma fitted on the dev ARKitScenes 1.5x / 2x clips
  ga       GeoAnchor + fallback (thresholds from calibrate.py)
  ft       control "方案 1": Depth Pro 2's focal head fine-tuned on the same training data, no geometry
           (baselines/ft_focal_head.py; included when runs/ft_head/focals_<split>.json exists)
  gt       GT focal (upper reference, not a method)

    env/bin/python code/part3/geoanchor/run_eval.py --run min_s0 --split test
    env/bin/python code/part3/geoanchor/run_eval.py --run min_s0 --split nyu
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
from calibrate import load_run, run_split  # noqa: E402
from geo import _legacy  # noqa: E402,F401
from geoanchor.fallback import apply as fallback  # noqa: E402
from paths import MANIFESTS, RAW, RUNS  # noqa: E402

TAU = 1.15
Q = ("abs_rel", "delta1", "rmse")
METHODS = ("dp2", "r0", "debias", "ga", "gt")


def fit_gamma(dev_meta):
    v = [math.log(m["r0_focal"] / m["f0"]) / math.log(m["f_gt"] / m["f0"]) for m in dev_meta
         if m["dataset"] == "arkit" and m["crop_factor"] in (1.5, 2.0) and np.isfinite(m["r0_focal"])
         and m["f_gt"] / m["f0"] >= 1.3]
    return float(np.median(v)), len(v)


def focals(m, delta, sigma, calib, gamma, ft=None):
    f0, r0 = m["f0"], m["r0_focal"]
    gate = np.isfinite(r0) and r0 / f0 >= TAU
    f_ga, adopted = fallback(f0, float(delta), float(sigma), m["T"], calib)
    fs = dict(dp2=f0, r0=r0 if gate else f0, debias=f0 * (r0 / f0) ** (1 / gamma) if gate else f0, ga=f_ga,
              gt=m["f_gt"])
    if ft is not None:
        fs["ft"] = ft[m["name"]]
    return fs, dict(r0=bool(gate), debias=bool(gate), ga=bool(adopted))


def video_job(args):
    try:
        return _video_job(args)
    except FileNotFoundError as ex:  # e.g. ETH3D raw GT is not on the server (dev only)
        return dict(missing_gt=str(ex))


def _video_job(args):
    m, fs, clip = args
    from e0_struct import DMAX, DMIN, depth_metrics, gt_depth
    z = np.load(f"{RAW}/{m['name']}.npz")
    inv, s, W = z["inv"], int(z["stride"]), int(z["W"])
    ds = clip["dataset"]
    fmap = {str(f["key"]): f for f in clip["frames"]}
    ks = [str(k) for k in z["keys"]]
    g = gt_depth(ds, clip["name"], ks, s, clip.get("vid"), clip["frames"][0].get("crop"), [fmap[k] for k in ks],
                 clip.get("sub", "arkit"))
    g = g[:, :inv.shape[1], :inv.shape[2]]
    inv = np.maximum(inv[:, :g.shape[1], :g.shape[2]].astype(np.float64), 1e-8)
    return {k: depth_metrics(f / (W * inv), g, DMIN[ds], DMAX[ds]) for k, f in fs.items()}


def nyu_job(args):
    m, fs, _ = args
    import e7_nyu
    z = np.load(f"{RAW}/{m['name']}.npz")
    x0, y0, w, h = (int(v) for v in z["window"])
    _, gt_full = e7_nyu.load(f"{os.path.expanduser('~/p3_data/nyu/x/val/official')}/{m['key']}.h5")
    full = np.zeros((480, 640), bool)
    a, b, c, d = e7_nyu.EIGEN
    full[a:b, c:d] = True
    gt = gt_full[y0:y0 + h, x0:x0 + w]
    valid = full[y0:y0 + h, x0:x0 + w] & np.isfinite(gt) & (gt > e7_nyu.DMIN) & (gt < e7_nyu.DMAX)
    inv = np.maximum(z["inv"][0].astype(np.float64), 1e-8)
    return {k: e7_nyu.course_metrics(f / (w * inv), gt, valid) for k, f in fs.items()}


def mean(rows, k):
    return {q: float(np.mean([r["metrics"][k][q] for r in rows])) for q in Q}


def not_worse(g, b):
    g, b = ({q: round(v[q], 3) for q in Q} for v in (g, b))
    return g["abs_rel"] <= b["abs_rel"] and g["delta1"] >= b["delta1"] and g["rmse"] <= b["rmse"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["dev", "test", "nyu"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    out = f"{RUNS}/{a.run}"
    calib = json.load(open(f"{out}/calib.json"))
    model, cfg = load_run(a.run)
    dd, _, _ = run_split(model, cfg, "dev")
    for m, yv in zip(dd["meta"], dd["y"].numpy()):
        m["f_gt"] = m["f0"] * math.exp(float(yv))
    gamma, n_g = fit_gamma([m for m in dd["meta"] if m["kind"] == "full"])
    d, delta, sigma = run_split(model, cfg, a.split)
    fts = {}
    for k, d_ in (("ft", "ft_head"), ("ft2", "ft_head_v2")):  # ft2: stage 1b, same multi-camera data as v2
        p_ = f"{RUNS}/{d_}/focals_{a.split}.json"
        if os.path.exists(p_):
            fts[k] = json.load(open(p_))
    ft = fts.get("ft")
    methods = METHODS + tuple(fts)
    clips = {}
    if a.split != "nyu":
        clips = {c["name"]: c for c in json.load(open(f"{MANIFESTS}/{a.split}.json"))}
    jobs, rows = [], []
    for i, m in enumerate(d["meta"]):
        if m["kind"] != "full":
            continue
        m = dict(m, f_gt=m["f0"] * math.exp(float(d["y"][i])))
        fs, adopt = focals(m, delta[i], sigma[i], calib, gamma, ft)
        for k, v in fts.items():
            fs[k] = v[m["name"]]
        rows.append(dict(clip=m["name"], dataset=m["dataset"], crop=m["crop_factor"], T=m["T"], f_gt=m["f_gt"],
                         delta=float(delta[i]), sigma=float(sigma[i]), focal=fs, adopted=adopt,
                         focal_err_pct={k: 100 * (f / m["f_gt"] - 1) for k, f in fs.items()}))
        jobs.append((m, fs, clips.get(m["name"])))
    with Pool(a.workers) as p:
        mets = p.map(nyu_job if a.split == "nyu" else video_job, jobs, chunksize=2)
    for r, mt in zip(rows, mets):
        r["metrics"] = mt
    skipped = [r["clip"] for r in rows if "missing_gt" in r["metrics"]]
    rows = [r for r in rows if "missing_gt" not in r["metrics"]]
    if skipped:
        print(f"skipped {len(skipped)} clips without GT depth: {skipped}")
    groups = {}
    for key in sorted({(r["dataset"], r["crop"]) for r in rows}):
        R = [r for r in rows if (r["dataset"], r["crop"]) == key]
        groups[f"{key[0]} {key[1]}x"] = dict(
            n=len(R), adopted={k: int(sum(r["adopted"][k] for r in R)) for k in ("r0", "debias", "ga")},
            focal_abs_err_median_pct={k: float(np.median([abs(r["focal_err_pct"][k]) for r in R])) for k in methods},
            **{k: mean(R, k) for k in methods})
    pooled = {k: mean(rows, k) for k in methods}
    # pre-registered verdicts (PREREG_stage1.md)
    unit = [g for g in groups if g.endswith(" 1.0x")]
    zoom = [g for g in groups if not g.endswith(" 1.0x")]
    rel = lambda a_, b_: 100 * (pooled[a_]["abs_rel"] / pooled[b_]["abs_rel"] - 1)  # noqa: E731
    verdicts = dict(
        V1_unit_not_worse_than_dp2={g: not_worse(groups[g]["ga"], groups[g]["dp2"]) for g in unit},
        V2_every_group_not_worse_than_dp2={g: not_worse(groups[g]["ga"], groups[g]["dp2"]) for g in groups},
        V3_pooled_abs_rel_vs_r0_pct=rel("ga", "r0"),
        V5_pooled_abs_rel_vs_debias_pct=rel("ga", "debias"),
        V7_zoom_groups_not_worse_than_r0={g: not_worse(groups[g]["ga"], groups[g]["r0"]) for g in zoom},
        pooled_abs_rel_vs_dp2_pct=rel("ga", "dp2"))
    if ft:
        verdicts["V4_pooled_abs_rel_vs_ft_pct"] = rel("ga", "ft")
        verdicts["V4_zoom_groups_not_worse_than_ft"] = {g: not_worse(groups[g]["ga"], groups[g]["ft"]) for g in zoom}
        verdicts["V4_pass"] = rel("ga", "ft") < 0 and not_worse(pooled["ga"], pooled["ft"])
    if "ft2" in fts:
        verdicts["V4b_pooled_abs_rel_vs_ft2_pct"] = rel("ga", "ft2")
        verdicts["V4b_pass"] = rel("ga", "ft2") < 0 and not_worse(pooled["ga"], pooled["ft2"])
    verdicts["V1_pass"] = all(verdicts["V1_unit_not_worse_than_dp2"].values())
    verdicts["V3_pass"] = verdicts["V3_pooled_abs_rel_vs_r0_pct"] <= -10 and not_worse(pooled["ga"], pooled["r0"])
    verdicts["V5_pass"] = verdicts["V5_pooled_abs_rel_vs_debias_pct"] <= -5 and not_worse(pooled["ga"], pooled["debias"])
    verdicts["V7_pass"] = all(verdicts["V7_zoom_groups_not_worse_than_r0"].values())
    res = dict(run=a.run, split=a.split, skipped_no_gt=skipped, calib=calib, gamma=gamma, gamma_n=n_g, groups=groups, pooled=pooled,
               verdicts=verdicts, rows=rows)
    json.dump(res, open(f"{out}/eval_{a.split}.json", "w"), indent=1, default=float)
    print(f"gamma (dev) = {gamma:.3f} from {n_g} clips; calib " + "/".join(f"{k} {v['kappa']}" for k, v in calib.items()))
    hdr = "group".ljust(14) + " n  adopt r0/db/ga " + "".join(f"{k:>22s}" for k in methods)
    print(hdr)
    for g, G in list(groups.items()) + [("pooled", dict(n=len(rows), adopted={}, **pooled))]:
        ad = "/".join(str(G["adopted"].get(k, "")) for k in ("r0", "debias", "ga")) if G["adopted"] else ""
        print(f"{g:14s} {G['n']:3d} {ad:>14s} " + "".join(
            f"   {G[k]['abs_rel']:.3f} {G[k]['delta1']:.3f} {G[k]['rmse']:.3f}" for k in methods))
    for k, v in verdicts.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
