"""E4 (part3/structfocal-plan.md section 18): frozen gate on SR-RAW real optical zoom, focal (= depth-scale) error.

Depth Pro 2 depth = f / (W * inv) with inv independent of f, so the focal's relative error is exactly the
global scale error of the metric depth map. Input: e0_struct.py summary (focal-only rows) + manifest_e4.json.

    python part3/structfocal/e4_eval.py results/figures/part3/structfocal/e4/e4_summary.json ~/p3_data/e0_pack/manifest_e4.json
"""
import json
import sys

import numpy as np

from e2_gate import TAU

BINS = (("short <50mm", 0, 50), ("mid 50-99mm", 50, 100), ("long >=100mm", 100, 1e9))


def stats(e):
    e = np.abs(np.asarray(e)) * 100
    return dict(median=float(np.median(e)), mean=float(np.mean(e)), over25=float(np.mean(e > 25)))


def main():
    rows, man = json.load(open(sys.argv[1])), {c["name"]: c for c in json.load(open(sys.argv[2]))}
    for x in rows:
        x["focal_mm"] = man[x["clip"]]["focal_mm"]
        fd, fs, fg = x["f_dp2_median"], x["f_struct"], x["f_gt"]
        x["accepted"] = fs is not None and fs / fd >= TAU
        x["e_dp2"], x["e_struct"] = fd / fg - 1, (fs if fs is not None else fd) / fg - 1
        x["e_gated"] = x["e_struct"] if x["accepted"] else x["e_dp2"]
    out, c1 = {}, True
    groups = [(n, [x for x in rows if lo <= x["focal_mm"] < hi]) for n, lo, hi in BINS] + [("pooled", rows)]
    for name, R in groups:
        d = dict(n=len(R), accepted=int(sum(x["accepted"] for x in R)), struct_votes=int(sum(x["f_struct"] is not None for x in R)),
                 dp2_signed_median_pct=float(np.median([x["e_dp2"] for x in R]) * 100),
                 **{k: stats([x[f"e_{k}"] for x in R]) for k in ("dp2", "struct", "gated")})
        d["change_pct"] = 100 * (d["gated"]["median"] / d["dp2"]["median"] - 1)
        d["not_worse"] = round(d["gated"]["median"], 1) <= round(d["dp2"]["median"], 1)
        if name != "pooled":
            c1 &= d["not_worse"]
        out[name] = d
        print(f"{name:13s} n={d['n']:3d} votes {d['struct_votes']:3d} acc {d['accepted']:3d}  DP2 signed {d['dp2_signed_median_pct']:+6.1f}%  "
              f"|err| median DP2 {d['dp2']['median']:5.1f}% struct {d['struct']['median']:5.1f}% gated {d['gated']['median']:5.1f}% "
              f"({d['change_pct']:+5.1f}%)  >25%: {d['dp2']['over25']:.2f}->{d['gated']['over25']:.2f}  not_worse={d['not_worse']}")
    per_mm = {}
    for mm in sorted({x["focal_mm"] for x in rows}):
        R = [x for x in rows if x["focal_mm"] == mm]
        per_mm[mm] = dict(n=len(R), accepted=int(sum(x["accepted"] for x in R)),
                          dp2_signed=float(np.median([x["e_dp2"] for x in R]) * 100),
                          gated_signed=float(np.median([x["e_gated"] for x in R]) * 100))
        print(f"  {mm:3d}mm n={len(R):2d} acc {per_mm[mm]['accepted']:2d}  DP2 {per_mm[mm]['dp2_signed']:+6.1f}%  gated {per_mm[mm]['gated_signed']:+6.1f}%")
    c2 = out["pooled"]["change_pct"] <= -10 and out["long >=100mm"]["change_pct"] <= -10
    print(f"criterion 1 (no bin worse): {c1}   criterion 2 (pooled and long >=10% lower): {c2}")
    json.dump(dict(tau=TAU, groups=out, per_mm=per_mm, criterion1=bool(c1), criterion2=bool(c2),
                   images=[{k: x[k] for k in ("clip", "focal_mm", "f_gt", "f_dp2_median", "f_struct", "accepted", "n_votes",
                                              "e_dp2", "e_gated")} for x in rows]),
              open(sys.argv[1].replace("_summary.json", "_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
