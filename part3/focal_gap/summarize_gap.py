"""Tables for the focal-gap experiment from gap_run.py JSON files.

    python part3/focal_gap/summarize_gap.py results/figures/part3/focal_gap > results/figures/part3/focal_gap/summary.md

`gap closed` = (metric(setting) - metric(pred)) / (metric(gt) - metric(pred)) for AbsRel; 100% means the
setting reaches the GT-focal result, 0% means no better than per-frame predicted focal.
"""
import glob
import json
import os
import sys
from collections import defaultdict

ORDER = ["pred", "median", "median_rescale_only", "gt", "video", "video_median_all", "video_gt"]


def main(d):
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json")))]
    runs = [r for r in runs if "settings" in r]
    by_model = defaultdict(list)
    for r in runs:
        by_model[r["model"]].append(r)
    print("# Focal-gap experiment (metric depth, no alignment)\n")
    print("Settings: `pred` per-frame predicted focal; `median` one focal = median of per-frame predictions; "
          "`gt` GT focal; `video*` Depth Pro 2 video mode (own focal = median of first window / all-frame median / GT). "
          "`median_rescale_only` = per-frame depth multiplied by f_med/f_pred without re-running (diagnostic).\n")
    for m, rs in by_model.items():
        print(f"## {m}\n")
        print("| clip | setting | AbsRel ↓ | δ1 ↑ | RMSE ↓ | fx used (GT) | fx err % | scale bias | scale log-std | scale jump %/frame | gap closed (AbsRel) |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        agg = defaultdict(list)
        for r in rs:
            s = r["settings"]
            base, top = s["pred"]["abs_rel"], s["gt"]["abs_rel"]
            for k in [k for k in ORDER if k in s]:
                v = s[k]
                gap = "" if abs(top - base) < 1e-9 else f"{100 * (v['abs_rel'] - base) / (top - base):.0f}%"
                print(f"| {r['clip']} | {k} | {v['abs_rel']:.4f} | {v['delta1']:.3f} | {v['rmse']:.3f} | "
                      f"{v['fx_median']:.0f} ({r['fx_gt']:.0f}) | {v['fx_err_median_pct']:.1f} | {v['scale_median']:.3f} | "
                      f"{v['scale_log_std']:.3f} | {v['scale_adjacent_jump_pct']:.2f} | {gap} |")
                for kk in ["abs_rel", "delta1", "rmse", "scale_log_std", "scale_adjacent_jump_pct", "fx_err_median_pct"]:
                    agg[(k, kk)].append(v[kk])
        print(f"\n**Mean over {len(rs)} clips**\n")
        print("| setting | AbsRel | δ1 | RMSE | fx err % | scale log-std | scale jump %/frame | AbsRel vs pred |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        mean = lambda k, kk: sum(agg[(k, kk)]) / len(agg[(k, kk)])
        for k in [k for k in ORDER if (k, "abs_rel") in agg]:
            rel = 100 * (mean(k, "abs_rel") / mean("pred", "abs_rel") - 1)
            print(f"| {k} | {mean(k, 'abs_rel'):.4f} | {mean(k, 'delta1'):.3f} | {mean(k, 'rmse'):.3f} | "
                  f"{mean(k, 'fx_err_median_pct'):.1f} | {mean(k, 'scale_log_std'):.3f} | "
                  f"{mean(k, 'scale_adjacent_jump_pct'):.2f} | {rel:+.1f}% |")
        t = rs[0].get("timing", {})
        print(f"\nTiming (s/frame, first clip): {t}\n")


if __name__ == "__main__":
    main(sys.argv[1])
