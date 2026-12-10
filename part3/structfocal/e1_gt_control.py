"""E1 pipeline control (part3/structfocal-plan.md, section 6): run StructFocal on GT depth instead of a model's depth.

If the pipeline and the Manhattan assumption are sound, the votes from GT depth must land on the GT focal
(Bonn: 542.8) whatever initial focal f0 we start from (f0 only picks and weights plane pairs).
Principal point = image center, as the method will assume for models (GT cx, cy are not used).

    python part3/structfocal/e1_gt_control.py --data ~/p3_data/bonn \
        --clips balloon2 crowd2 person_tracking2 --out results/figures/part3/structfocal/e1
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "focal_gap"))
from structfocal import aggregate, frame_votes, weighted_median  # noqa: E402
from gap_data import bonn  # noqa: E402


def run_clip(clip, f0, dmax=5.0):
    H, W = clip["depth"].shape[1:]
    cx, cy = (W - 1) / 2, (H - 1) / 2
    allv, per_frame = [], []
    for t, z in enumerate(clip["depth"]):
        valid = (z > 0.3) & (z < dmax)
        v = frame_votes(z, valid, f0, cx, cy)
        for x in v:
            x["t"] = t
        allv += v
        if v:
            per_frame.append(weighted_median(np.array([x["f"] for x in v]), np.array([x["w"] for x in v])))
        else:
            per_frame.append(None)
    f, info = aggregate(allv, f0)
    return f, info, allv, per_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/p3_data/bonn"))
    ap.add_argument("--clips", nargs="+", default=["balloon2", "crowd2", "person_tracking2"])
    ap.add_argument("--f0", nargs="+", type=float, default=[460.0, 543.0, 640.0])
    ap.add_argument("--n", type=int, default=110)
    ap.add_argument("--out", default="results/figures/part3/structfocal/e1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = []
    fig, axes = plt.subplots(len(a.clips), 2, figsize=(11, 3.2 * len(a.clips)), squeeze=False)
    for r, name in enumerate(a.clips):
        clip = bonn(a.data, name, n=a.n)
        f_gt = float(clip["K"][0, 0])
        for f0 in a.f0:
            f, info, votes, pf = run_clip(clip, f0)
            pfa = np.array([x for x in pf if x is not None])
            row = dict(clip=clip["name"], f_gt=f_gt, f0=f0, f_struct=f,
                       err_pct=None if f is None else 100 * (f / f_gt - 1),
                       n_votes=info["n_votes"], w_sum=info["w_sum"], fwhm_pct=info.get("fwhm_pct"),
                       share_5pct=info.get("share_5pct"),
                       frames_with_votes=int(len(pfa)), frames=len(pf),
                       per_frame_median_abs_err_pct=float(np.median(np.abs(pfa / f_gt - 1)) * 100) if len(pfa) else None,
                       per_frame_p90_abs_err_pct=float(np.percentile(np.abs(pfa / f_gt - 1), 90) * 100) if len(pfa) else None)
            summary.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if f0 == a.f0[-1]:
                ax = axes[r, 0]
                ax.plot(np.exp(info["grid"]), info["dens"] / info["dens"].max(), "k-", lw=1.5, label="video vote density")
                ax.axvline(f_gt, color="g", ls="--", label=f"GT {f_gt:.0f}")
                ax.axvline(f0, color="r", ls=":", label=f"start f0 {f0:.0f}")
                ax.axvline(f, color="b", lw=1, label=f"StructFocal {f:.0f}")
                ax.set_xlim(300, 1000)
                ax.set_title(f"{clip['name']}: votes from GT depth")
                ax.legend(fontsize=7)
                ax2 = axes[r, 1]
                t = [i for i, x in enumerate(pf) if x is not None]
                ax2.plot(t, pfa, ".", ms=4, label="single-frame estimate")
                ax2.axhline(f_gt, color="g", ls="--")
                ax2.axhline(f, color="b", lw=1)
                ax2.set_ylim(300, 1000)
                ax2.set_xlabel("frame")
                ax2.set_title("single frame vs video")
                ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "e1_votes.png"), dpi=110)
    json.dump(summary, open(os.path.join(a.out, "e1_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
