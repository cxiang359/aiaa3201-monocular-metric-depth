"""E2: frozen fallback gate (part3/structfocal-plan.md section 17) applied to e0_struct.py summaries.

Per clip: use the StructFocal focal if it exists and r = f_struct / f_dp2 >= TAU (one-sided), else keep Depth Pro 2's
own focal (output identical to the model). Needs no GT. Baseline = the summary's `dp2_frame` setting, which for
video-mode runs (--model depthpro2-h-video) is the video mode's single clip focal.

    python part3/structfocal/e2_gate.py results/figures/part3/structfocal/e2/e2_test_summary.json
"""
import json
import sys

import numpy as np

TAU = 1.15
Q = ("abs_rel", "delta1", "rmse")


def gated(x, tau=TAU):
    ok = x["f_struct"] is not None and x["f_struct"] / x["f_dp2_median"] >= tau
    return x["depth"]["struct" if ok else "dp2_frame"], ok


def mean(rows, fn):
    return {q: float(np.mean([fn(x)[q] for x in rows])) for q in Q}


def not_worse(g, b):
    r = {q: round(v, 3) for q, v in g.items()}, {q: round(v, 3) for q, v in b.items()}
    return r[0]["abs_rel"] <= r[1]["abs_rel"] and r[0]["delta1"] >= r[1]["delta1"] and r[0]["rmse"] <= r[1]["rmse"]


def main():
    rows = [x for p in sys.argv[1:] for x in json.load(open(p)) if "depth" in x]
    groups = sorted({(x["dataset"], x.get("crop_factor", 1.0)) for x in rows})
    out, all_ok = [], True
    for ds, c in groups:
        R = [x for x in rows if x["dataset"] == ds and x.get("crop_factor", 1.0) == c]
        b, g = mean(R, lambda x: x["depth"]["dp2_frame"]), mean(R, lambda x: gated(x)[0])
        nw = not_worse(g, b)
        all_ok &= nw
        acc = sum(gated(x)[1] for x in R)
        fe = np.median([x["err_dp2_pct"] for x in R])
        out.append(dict(dataset=ds, crop=c, clips=len(R), accepted=acc, dp2_focal_err_median_pct=float(fe),
                        baseline=b, gated=g, abs_rel_change_pct=100 * (g["abs_rel"] / b["abs_rel"] - 1), not_worse=nw))
        print(f"{ds:6s} {c:.1f}x  n={len(R):2d} accepted {acc:2d}  DP2 focal err {fe:+6.1f}%  "
              f"AbsRel {b['abs_rel']:.3f}->{g['abs_rel']:.3f} ({out[-1]['abs_rel_change_pct']:+5.1f}%)  "
              f"d1 {b['delta1']:.3f}->{g['delta1']:.3f}  RMSE {b['rmse']:.3f}->{g['rmse']:.3f}  not_worse={nw}")
    b, g = mean(rows, lambda x: x["depth"]["dp2_frame"]), mean(rows, lambda x: gated(x)[0])
    pooled = 100 * (g["abs_rel"] / b["abs_rel"] - 1)
    print(f"pooled n={len(rows)}  AbsRel {b['abs_rel']:.3f}->{g['abs_rel']:.3f} ({pooled:+.1f}%)  "
          f"d1 {b['delta1']:.3f}->{g['delta1']:.3f}  RMSE {b['rmse']:.3f}->{g['rmse']:.3f}")
    ark = {o["crop"]: o["abs_rel_change_pct"] for o in out if o["dataset"] == "arkit"}
    c1 = all_ok
    c2 = pooled <= -10 and not_worse(g, b) and all(ark.get(k, 0) <= -10 for k in (1.5, 2.0))
    print(f"criterion 1 (no group worse): {c1}   criterion 2 (>=10% pooled and ARKit 1.5x/2x): {c2}")
    json.dump(dict(tau=TAU, groups=out, pooled=dict(baseline=b, gated=g, abs_rel_change_pct=pooled),
                   criterion1=bool(c1), criterion2=bool(c2)), open(sys.argv[1].replace("_summary.json", "_gate.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
