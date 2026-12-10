"""E5 post-hoc (NOT pre-registered; part3/structfocal-plan.md section 19.2): FocalUnshrink under the original repo's
own protocol -- beta and mu fitted on the target dataset itself, 2-fold cross-fit by sequence (seed 0), with the zoom
factor of each pair known (SR-RAW: EXIF focal ratio, as the repo's s_true; E2: nominal crop factor).
This uses zoom-ratio labels of the target set, so it is an optimistic reference for FocalUnshrink, not a deployable
setting. Reads e5_summary.json (focals) and writes e5_posthoc.json.

    python part3/structfocal/e5_posthoc.py
"""
import json
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e5_unshrink import DATA, RES, base, combine, short_side, unshrink  # noqa: E402
from e0_struct import DMAX, DMIN, depth_metrics, gt_depth  # noqa: E402


def slope(xs, ys):
    xs, ys = np.array(xs), np.array(ys)
    return float((xs * ys).sum() / (xs * xs).sum())


def crossfit(items, seq_of, zoom_of, g_of):
    """items grouped by sequence; per fold: beta = pooled slope of log(g/g_ref) on log(zoom/zoom_ref) within each
    sequence (ref = its least-zoomed item), mu = mean log g of the least-zoomed items. Returns {id: (beta, mu)}."""
    seqs = sorted({seq_of(x) for x in items})
    half = set(np.random.default_rng(0).permutation(seqs)[: len(seqs) // 2])
    out = {}
    for fold in (True, False):
        fit = [x for x in items if (seq_of(x) in half) == fold]
        by = {}
        for x in fit:
            by.setdefault(seq_of(x), []).append(x)
        xs, ys, mus = [], [], []
        for v in by.values():
            v = sorted(v, key=zoom_of)
            r = v[0]
            mus.append(np.log(g_of(r)))
            for x in v[1:]:
                if zoom_of(x) > zoom_of(r):
                    xs.append(np.log(zoom_of(x) / zoom_of(r)))
                    ys.append(np.log(g_of(x) / g_of(r)))
        b, mu = slope(xs, ys), float(np.mean(mus))
        for x in items:
            if (seq_of(x) in half) != fold:
                out[x["clip"]] = (b, mu)
    return out


def main():
    S = json.load(open(f"{RES}/e5/e5_summary.json"))
    res = {}
    # SR-RAW
    rows = S["e4_rows"]
    for x in rows:
        x["short"] = short_side(x["clip"], "depthpro2-h", [f"{DATA}/e4raw"])
        x["f_dp2"] = x["f_gt"] * (1 + x["err_pct"]["dp2"] / 100)
    bm = crossfit(rows, lambda x: x["clip"].split("_")[1], lambda x: x["focal_mm"], lambda x: x["f_dp2"] / x["short"])
    for x in rows:
        b, mu = bm[x["clip"]]
        fu = unshrink(x["f_dp2"], x["short"], b, mu)
        x["err_pct"]["fu_xfit"] = 100 * (fu / x["f_gt"] - 1)
        x["err_pct"]["ours_fu_xfit"] = 100 * (combine(fu, x["f_struct"]) / x["f_gt"] - 1)
        x["beta"] = b
    bins = (("short <50mm", 0, 50), ("mid 50-99mm", 50, 100), ("long >=100mm", 100, 1e9), ("pooled", 0, 1e9))
    ks = ("dp2", "ours", "fu_xfit", "ours_fu_xfit")
    res["srraw_betas"] = sorted({round(x["beta"], 3) for x in rows})
    res["srraw"] = {}
    for n, lo, hi in bins:
        R = [x for x in rows if lo <= x["focal_mm"] < hi]
        res["srraw"][n] = {k: dict(abs_median=float(np.median([abs(x["err_pct"][k]) for x in R])),
                                   signed_median=float(np.median([x["err_pct"][k] for x in R]))) for k in ks}
        print(f"SR-RAW {n:13s} n={len(R):3d} " + " ".join(
            f"{k} {res['srraw'][n][k]['abs_median']:5.1f} ({res['srraw'][n][k]['signed_median']:+5.1f})" for k in ks))
    print("SR-RAW betas per fold", res["srraw_betas"])
    # E2 test set
    man = {c["name"]: c for c in json.load(open(f"{DATA}/e0_pack/manifest_test.json"))}
    rows = S["e2_rows"]
    raw, model = f"{DATA}/e0_raw_test", "depthpro2-h-video"
    for x in rows:
        x["short"] = short_side(x["clip"], model, [raw])
    bm = {}
    for ds in ("arkit", "bonn"):
        R = [x for x in rows if x["dataset"] == ds]
        bm.update(crossfit(R, lambda x: base(x["clip"]), lambda x: x["crop"], lambda x: x["focal"]["dp2"] / x["short"]))
    Q = ("abs_rel", "delta1", "rmse")
    for x in rows:
        b, mu = bm[x["clip"]]
        fu = unshrink(x["focal"]["dp2"], x["short"], b, mu)
        x["beta"] = b
        c = man[x["clip"]]
        z = np.load(f"{raw}/{model}_{x['clip']}.npz")
        inv, s, W = z["inv"], int(z["stride"]), int(z["W"])
        fmap = {str(f["key"]): f for f in c["frames"]}
        kk = [str(k) for k in z["keys"]]
        g = gt_depth(x["dataset"], x["clip"], kk, s, c.get("vid"), c["frames"][0].get("crop"), [fmap[k] for k in kk],
                     c.get("sub", "arkit"))[:, :inv.shape[1], :inv.shape[2]]
        for k, f in (("fu_xfit", fu), ("ours_fu_xfit", combine(fu, x["focal"]["ours"] if x["focal"]["ours"] != x["focal"]["dp2"] else None))):
            x["depth"][k] = depth_metrics(f / (W * np.maximum(inv, 1e-8)), g, DMIN[x["dataset"]], DMAX[x["dataset"]])
            x["err_pct"][k] = 100 * (f / x["f_gt"] - 1)
    ks = ("dp2", "ours", "fu_xfit", "ours_fu_xfit")
    res["e2_betas"] = {ds: sorted({round(x["beta"], 3) for x in rows if x["dataset"] == ds}) for ds in ("arkit", "bonn")}
    res["e2"] = []
    for ds, cr in sorted({(x["dataset"], x["crop"]) for x in rows}):
        R = [x for x in rows if x["dataset"] == ds and x["crop"] == cr]
        e = dict(dataset=ds, crop=cr, **{k: {q: float(np.mean([x["depth"][k][q] for x in R])) for q in Q} for k in ks})
        res["e2"].append(e)
        print(f"E2 {ds:5s} {cr:.1f}x AbsRel " + " ".join(f"{k} {e[k]['abs_rel']:.3f}" for k in ks))
    res["e2_pooled"] = {k: {q: float(np.mean([x["depth"][k][q] for x in rows])) for q in Q} for k in ks}
    print("E2 pooled " + " ".join(f"{k} {v['abs_rel']:.3f}/{v['delta1']:.3f}/{v['rmse']:.3f}" for k, v in res["e2_pooled"].items()))
    print("E2 betas per fold", res["e2_betas"])
    json.dump(res, open(f"{RES}/e5/e5_posthoc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
