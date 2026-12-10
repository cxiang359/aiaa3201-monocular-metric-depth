"""Figure + table for E1 v2 (e1_multi.py output): per dataset, the angle of near-orthogonal plane pairs at the GT
focal, and the focal recovered from right angles (start f0 = 1.18 x GT) as % error.

    python part3/structfocal/e1_multi_plot.py --dir results/figures/part3/structfocal/e1_multi
"""
import argparse
import glob
import json
import os

import numpy as np

ORDER = ["arkit", "arkit_lidar", "eth3d", "sintel", "tum", "bonn", "kitti"]
LABEL = {"arkit": "ARKitScenes\n(laser scan)", "arkit_lidar": "ARKitScenes\n(iPad LiDAR)",
         "eth3d": "ETH3D\n(laser scan)", "sintel": "Sintel\n(synthetic)", "tum": "TUM RGB-D\n(Kinect v1)",
         "bonn": "Bonn\n(Xtion)", "kitti": "KITTI\n(Velodyne)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/figures/part3/structfocal/e1_multi")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [s for s in ORDER if os.path.exists(f"{a.dir}/{s}_summary.json")]
    angs, errs, lines = [], [], []
    for s in sets:
        summ = json.load(open(f"{a.dir}/{s}_summary.json"))
        pairs = json.load(open(f"{a.dir}/{s}_pairs.json"))
        ang = np.array([r["ang_gt"] for rows in pairs.values() for r in rows if r["ang_gt"] >= 70])
        e = np.array([c["err_pct_x1.18"] for c in summ if c["err_pct_x1.18"] is not None])
        nofocal = sum(c["err_pct_x1.18"] is None for c in summ)
        angs.append(ang)
        errs.append(e)
        lines.append(f"| {LABEL[s].replace(chr(10), ' ')} | {len(summ)} | {len(ang)} | {np.median(ang):.1f} | "
                     f"{(ang >= 88).mean() * 100:.0f}% | "
                     + (f"{np.median(np.abs(e)):.1f}% | {np.max(np.abs(e)):.1f}% | {(np.abs(e) <= 2).sum()}/{len(e)} | {(np.abs(e) <= 3).sum()}/{len(e)} | "
                        if len(e) else "– | – | 0/0 | 0/0 | ")
                     + f"{nofocal} |")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    x = np.arange(len(sets))
    ax[0].violinplot([np.clip(v, 70, 90) for v in angs], x, showmedians=True, widths=0.8)
    ax[0].axhline(90, color="g", ls="--", lw=1)
    ax[0].set_xticks(x, [LABEL[s] for s in sets], fontsize=7.5)
    ax[0].set_ylabel("angle at GT focal (deg)")
    ax[0].set_title("near-orthogonal plane pairs in GT geometry")
    for i, e in enumerate(errs):
        ax[1].scatter(np.full(len(e), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(e)), e, s=14)
    ax[1].axhspan(-2, 2, color="g", alpha=0.12, label="+-2 % (E1 pass band)")
    ax[1].axhline(0, color="g", lw=1)
    ax[1].set_xticks(x, [LABEL[s] for s in sets], fontsize=7.5)
    ax[1].set_ylabel("focal from right angles vs GT (%)")
    ax[1].set_title("per-clip recovered focal (start f0 = 1.18 x GT)")
    ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f"{a.dir}/e1_multi.png", dpi=120)
    hdr = ("| dataset | clips | ortho pairs | median angle | within 2 deg | median abs err | max abs err | "
           "clips within +-2% | within +-3% | clips w/o estimate |\n|---|---|---|---|---|---|---|---|---|---|")
    open(f"{a.dir}/e1_multi_table.md", "w").write(hdr + "\n" + "\n".join(lines) + "\n")
    print(hdr)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
