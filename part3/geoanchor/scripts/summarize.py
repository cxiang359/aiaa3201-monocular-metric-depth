"""Collect eval_<split>.json of every run into one Markdown table + JSON (results/figures/part3/geoanchor/).

    env/bin/python code/part3/geoanchor/scripts/summarize.py --out /data/disk1/scratch/jzhao469/geoanchor/summary
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import RUNS  # noqa: E402

ORDER = ["v2", "v2_no_sun", "v2_no_bound", "v2_smoothl1", "geo_only", "min_s0", "ab_no_vp", "ab_no_shape_err", "ab_no_over", "ab_no_noharm", "ab_init_struct",
         "ab_pool_mean", "ab_no_geo"]


def fmt(m):
    return f"{m['abs_rel']:.3f} / {m['delta1']:.3f} / {m['rmse']:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [r for r in ORDER if os.path.isdir(f"{RUNS}/{r}")]
    md, js = [], {}
    for split in ("test", "nyu"):
        res = {r: json.load(open(f"{RUNS}/{r}/eval_{split}.json")) for r in runs
               if os.path.exists(f"{RUNS}/{r}/eval_{split}.json")}
        if not res:
            continue
        first = res[next(iter(res))]
        groups = list(first["groups"])
        md.append(f"## {split}\n\nAbsRel / δ1 / RMSE；每组括号内为 GeoAnchor 采纳数。\n")
        md.append("| 方法 | " + " | ".join(groups) + " | 合并 |")
        md.append("|" + " --- |" * (len(groups) + 2))
        for k, name in (("dp2", "Depth Pro 2"), ("r0", "R0 (StructFocal + 门控)"), ("debias", "常数去偏 (3c)"),
                        ("ft", "微调焦距头 v1 (方案 1)"), ("ft2", "微调焦距头 v2 (多相机)"), ("gt", "GT 焦距（参照）")):
            if k in first["pooled"]:
                md.append(f"| {name} | " + " | ".join(fmt(first["groups"][g][k]) for g in groups) +
                          f" | {fmt(first['pooled'][k])} |")
        for r, e in res.items():
            md.append(f"| GeoAnchor `{r}` | " + " | ".join(
                f"{fmt(e['groups'][g]['ga'])} ({e['groups'][g]['adopted']['ga']})" for g in groups) +
                f" | {fmt(e['pooled']['ga'])} |")
        md.append("")
        md.append("| run | κ 单图 / 视频 | V1 | V3 vs R0 | V5 vs 去偏 | V7 | V4 vs 微调头 |")
        md.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r, e in res.items():
            v, c = e["verdicts"], e["calib"]
            md.append(f"| `{r}` | {c['single']['kappa']} / {c['video']['kappa']} | {v['V1_pass']} | "
                      f"{v['V3_pooled_abs_rel_vs_r0_pct']:+.1f}% ({v['V3_pass']}) | "
                      f"{v['V5_pooled_abs_rel_vs_debias_pct']:+.1f}% ({v['V5_pass']}) | {v['V7_pass']} | "
                      f"{v.get('V4_pooled_abs_rel_vs_ft_pct', float('nan')):+.1f}% ({v.get('V4_pass')}) |")
        md.append("")
        js[split] = {r: dict(groups=e["groups"], pooled=e["pooled"], verdicts=e["verdicts"], calib=e["calib"],
                             gamma=e["gamma"]) for r, e in res.items()}
    open(f"{a.out}/summary.md", "w").write("\n".join(md))
    json.dump(js, open(f"{a.out}/summary.json", "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
