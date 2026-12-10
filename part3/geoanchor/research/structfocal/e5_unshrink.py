"""E5 (part3/structfocal-plan.md section 19): FocalUnshrink baseline on the E2 test set and SR-RAW (E4).

FocalUnshrink (Zoom In, Scale Out, arXiv 2611.17903; repo src/analysis.py focal_deshrink / focal_beta):
    log f_hat = mu + beta (log f - mu)   ->   log f_c = mu + (log f_hat - mu) / beta,   depth *= f_c / f_hat.
Ported to un-resized crops by working in normalised focal g = f / short side. beta and mu are fitted on the dev set
only (E0 / E3 / E3b / E3v summaries); the test sets never enter the fit. Depth Pro 2's depth = f / (W inv), so a new
focal only rescales the cached inverse depth; no new inference.

    python part3/structfocal/e5_unshrink.py
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e0_struct import DMAX, DMIN, depth_metrics, gt_depth  # noqa: E402
from e2_gate import TAU, not_worse  # noqa: E402

RES = "results/figures/part3/structfocal"
DATA = os.path.expanduser("~/p3_data")
DEV = dict(video=["e0_video/e0_video_summary.json", "e3v/e3v_arkit_summary.json", "e3v/e3v_tum_summary.json",
                  "e3v/e3v_eth3d_summary.json"],
           frame=["e0/e0_summary.json", "e3/e3_summary.json", "e3b/e3b_tum_summary.json", "e3b/e3b_eth3d_summary.json"])
RAWDIR = dict(video=[f"{DATA}/e0_raw"], frame=[f"{DATA}/e0_raw", f"{DATA}/e4raw"])
Q = ("abs_rel", "delta1", "rmse")


def base(clip):
    """Sequence id shared by a clip's 1.0x / 1.5x / 2x versions: drop the 'arkitc15_' style prefix."""
    return clip.split("_", 1)[1]


def short_side(clip, model, dirs):
    for d in dirs:
        p = f"{d}/{model}_{clip}.npz"
        if os.path.exists(p):
            z = np.load(p)
            return float(min(int(z["W"]), int(z["H"])))
    raise FileNotFoundError(clip)


def fit(mode):
    model = "depthpro2-h-video" if mode == "video" else "depthpro2-h"
    rows = {}
    for f in DEV[mode]:
        for x in json.load(open(f"{RES}/{f}")):
            c = float(x.get("crop_factor", 1.0))
            g = x["f_dp2_median"] / short_side(x["clip"], model, RAWDIR[mode])
            rows.setdefault((x["dataset"], base(x["clip"])), {})[c] = g
    xs, ys, mus = [], [], []
    for (ds, b), r in rows.items():
        if 1.0 not in r:
            continue
        mus.append(np.log(r[1.0]))
        for c, g in r.items():
            if c > 1:
                xs.append(np.log(c))
                ys.append(np.log(g / r[1.0]))
    xs, ys = np.array(xs), np.array(ys)
    beta = float((xs * ys).sum() / (xs * xs).sum())  # slope through the origin, pooled (focal_beta)
    return dict(beta=beta, alpha=1 - beta, mu=float(np.mean(mus)), g_prior=float(np.exp(np.mean(mus))),
                n_seq=len(mus), n_pairs=len(xs))


def unshrink(f_hat, short, beta, mu):
    return float(np.exp(mu + (np.log(f_hat / short) - mu) / beta) * short)


def combine(f_fu, f_struct):
    return f_struct if f_struct is not None and f_struct / f_fu >= TAU else f_fu


def e2_test(P):
    man = {c["name"]: c for c in json.load(open(f"{DATA}/e0_pack/manifest_test.json"))}
    rows = json.load(open(f"{RES}/e2/e2_test_summary.json"))
    model, raw = "depthpro2-h-video", f"{DATA}/e0_raw_test"
    # secondary setting: mu from the target dataset's own 1.0x clips, 2-fold cross-fit by sequence (seed 0)
    rng = np.random.default_rng(0)
    for ds in sorted({x["dataset"] for x in rows}):
        seqs = sorted({base(x["clip"]) for x in rows if x["dataset"] == ds})
        half = set(rng.permutation(seqs)[: len(seqs) // 2])
        for x in rows:
            if x["dataset"] != ds:
                continue
            other = [y for y in rows if y["dataset"] == ds and y.get("crop_factor", 1.0) == 1.0
                     and (base(y["clip"]) in half) != (base(x["clip"]) in half)]
            x["_mu_own"] = float(np.mean([np.log(y["f_dp2_median"] / short_side(y["clip"], model, [raw])) for y in other]))
    out = []
    for x in rows:
        c = man[x["clip"]]
        z = np.load(f"{raw}/{model}_{x['clip']}.npz")
        inv, fp, s, W, H = z["inv"], z["f"], int(z["stride"]), int(z["W"]), int(z["H"])
        short, f0 = float(min(W, H)), x["f_dp2_median"]
        fu = unshrink(f0, short, P["beta"], P["mu"])
        fu_own = unshrink(f0, short, P["beta"], x["_mu_own"])
        gated = x["f_struct"] if x["f_struct"] is not None and x["f_struct"] / f0 >= TAU else f0
        foc = dict(dp2=f0, ours=gated, fu=fu, fu_own=fu_own, ours_fu=combine(fu, x["f_struct"]))
        fmap = {str(f["key"]): f for f in c["frames"]}
        ks = [str(k) for k in z["keys"]]
        g = gt_depth(x["dataset"], x["clip"], ks, s, c.get("vid"), c["frames"][0].get("crop"), [fmap[k] for k in ks],
                     c.get("sub", "arkit"))[:, :inv.shape[1], :inv.shape[2]]
        d = {k: depth_metrics(f / (W * np.maximum(inv, 1e-8)), g, DMIN[x["dataset"]], DMAX[x["dataset"]])
             for k, f in foc.items()}
        # sanity: dp2 / ours must reproduce E2 (dp2_frame is the video mode's single focal)
        assert abs(d["dp2"]["abs_rel"] - x["depth"]["dp2_frame"]["abs_rel"]) < 1e-6, x["clip"]
        out.append(dict(clip=x["clip"], dataset=x["dataset"], crop=x.get("crop_factor", 1.0), f_gt=x["f_gt"],
                        focal={k: v for k, v in foc.items()}, err_pct={k: 100 * (v / x["f_gt"] - 1) for k, v in foc.items()},
                        depth=d))
        print(f"{x['clip']:32s} err% " + " ".join(f"{k} {v:+6.1f}" for k, v in out[-1]["err_pct"].items())
              + "  AbsRel " + " ".join(f"{k} {v['abs_rel']:.3f}" for k, v in d.items()), flush=True)
    return out


def judge_e2(rows, methods=("ours", "fu", "fu_own", "ours_fu")):
    mean = lambda R, k: {q: float(np.mean([x["depth"][k][q] for x in R])) for q in Q}
    groups = sorted({(x["dataset"], x["crop"]) for x in rows})
    res = dict(groups=[], pooled={}, verdict={})
    for ds, c in groups:
        R = [x for x in rows if x["dataset"] == ds and x["crop"] == c]
        e = dict(dataset=ds, crop=c, n=len(R), dp2_focal_err_median_pct=float(np.median([x["err_pct"]["dp2"] for x in R])),
                 **{k: mean(R, k) for k in ("dp2",) + methods},
                 **{f"{k}_focal_err_median_pct": float(np.median([x["err_pct"][k] for x in R])) for k in methods})
        res["groups"].append(e)
    res["pooled"] = {k: mean(rows, k) for k in ("dp2",) + methods}
    for k in methods:
        c1 = all(not_worse(g[k], g["dp2"]) for g in res["groups"])
        pooled = 100 * (res["pooled"][k]["abs_rel"] / res["pooled"]["dp2"]["abs_rel"] - 1)
        ark = {g["crop"]: 100 * (g[k]["abs_rel"] / g["dp2"]["abs_rel"] - 1) for g in res["groups"] if g["dataset"] == "arkit"}
        c2 = pooled <= -10 and not_worse(res["pooled"][k], res["pooled"]["dp2"]) and all(ark[c] <= -10 for c in (1.5, 2.0))
        res["verdict"][k] = dict(criterion1=bool(c1), criterion2=bool(c2), pooled_abs_rel_change_pct=pooled)
    return res


def e4(P):
    rows = json.load(open(f"{RES}/e4/e4_eval.json"))["images"]
    out = []
    for x in rows:
        short = short_side(x["clip"], "depthpro2-h", [f"{DATA}/e4raw"])
        f0 = x["f_dp2_median"]
        fu = unshrink(f0, short, P["beta"], P["mu"])
        foc = dict(dp2=f0, ours=f0 * (1 + x["e_gated"]) / (1 + x["e_dp2"]), fu=fu, ours_fu=combine(fu, x["f_struct"]))
        out.append(dict(clip=x["clip"], focal_mm=x["focal_mm"], f_gt=x["f_gt"], f_struct=x["f_struct"],
                        err_pct={k: 100 * (v / x["f_gt"] - 1) for k, v in foc.items()}))
    bins = (("short <50mm", 0, 50), ("mid 50-99mm", 50, 100), ("long >=100mm", 100, 1e9), ("pooled", 0, 1e9))
    res = dict(groups={}, per_mm={}, verdict={})
    for name, lo, hi in bins:
        R = [x for x in out if lo <= x["focal_mm"] < hi]
        res["groups"][name] = dict(n=len(R), **{k: dict(abs_median=float(np.median([abs(x["err_pct"][k]) for x in R])),
                                                         signed_median=float(np.median([x["err_pct"][k] for x in R])),
                                                         over25=float(np.mean([abs(x["err_pct"][k]) > 25 for x in R])))
                                                for k in ("dp2", "ours", "fu", "ours_fu")})
    for mm in sorted({x["focal_mm"] for x in out}):
        R = [x for x in out if x["focal_mm"] == mm]
        res["per_mm"][mm] = {k: float(np.median([x["err_pct"][k] for x in R])) for k in ("dp2", "ours", "fu", "ours_fu")}
    G = res["groups"]
    for k in ("ours", "fu", "ours_fu"):
        c1 = all(round(G[b][k]["abs_median"], 1) <= round(G[b]["dp2"]["abs_median"], 1) for b, *_ in bins[:3])
        ch = {b: 100 * (G[b][k]["abs_median"] / G[b]["dp2"]["abs_median"] - 1) for b in ("pooled", "long >=100mm")}
        res["verdict"][k] = dict(criterion1=bool(c1), criterion2=bool(all(v <= -10 for v in ch.values())), change_pct=ch)
    return res, out


def main():
    os.makedirs(f"{RES}/e5", exist_ok=True)
    P = {m: fit(m) for m in ("video", "frame")}
    for m, p in P.items():
        print(f"fit [{m}] beta {p['beta']:.3f} (alpha {p['alpha']:.3f})  mu {p['mu']:.3f} (g {p['g_prior']:.3f})  "
              f"{p['n_seq']} seqs, {p['n_pairs']} zoom pairs")
    rows = e2_test(P["video"])
    J = judge_e2(rows)
    print("\nE2 test set (baseline Depth Pro 2 video mode)")
    for g in J["groups"]:
        print(f"  {g['dataset']:5s} {g['crop']:.1f}x n={g['n']:2d} DP2 f-err {g['dp2_focal_err_median_pct']:+6.1f}%  AbsRel dp2 "
              f"{g['dp2']['abs_rel']:.3f} | " + " ".join(f"{k} {g[k]['abs_rel']:.3f} ({g[k + '_focal_err_median_pct']:+.1f}%)"
                                                   for k in ("ours", "fu", "fu_own", "ours_fu")))
    print("  pooled " + " ".join(f"{k} {v['abs_rel']:.3f}/{v['delta1']:.3f}/{v['rmse']:.3f}" for k, v in J["pooled"].items()))
    for k, v in J["verdict"].items():
        print(f"  verdict {k}: {v}")
    R4, rows4 = e4(P["frame"])
    print("\nE4 SR-RAW (|focal err| median %, signed median %)")
    for b, g in R4["groups"].items():
        print(f"  {b:13s} n={g['n']:3d} " + " ".join(f"{k} {g[k]['abs_median']:5.1f} ({g[k]['signed_median']:+5.1f})"
                                                    for k in ("dp2", "ours", "fu", "ours_fu")))
    for mm, v in R4["per_mm"].items():
        print(f"    {mm:3d}mm " + " ".join(f"{k} {e:+6.1f}" for k, e in v.items()))
    for k, v in R4["verdict"].items():
        print(f"  verdict {k}: {v}")
    json.dump(dict(fit=P, e2_test=J, e2_rows=rows, e4=R4, e4_rows=rows4), open(f"{RES}/e5/e5_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
