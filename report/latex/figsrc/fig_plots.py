"""Plain paper-style plots: ablation, focal-only analysis, per-frame scale on the course clip."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from style import *

# Plain style: serif font matching the Times body text, full box, inward ticks, light grid.
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.5,
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.labelcolor": "black",
    "text.color": "black",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "legend.frameon": True,
    "legend.edgecolor": "0.75",
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
})
C0, C1, C2, C3 = "0.72", "#7FA7D1", "#3B6FB6", "#1F3F73"   # light gray -> dark blue
GRID = dict(color="0.88", lw=0.4)

# ---------------------------------------------------------------- ablation: grouped bars
data = {  # AbsRel after each module (round 4 / round 5 main tables)
    "NYU": [0.115169, 0.101507, 0.101182, 0.101182],
    "KITTI": [0.115824, 0.086542, 0.086522, 0.086520],
    "Sintel held-out": [0.807424, 0.778518, 0.789749, 0.788721],
}
labels = ["DP2-H+", "+CS", "+CS+VS", "+CS+VS+HF (CoScale)"]
cols = [C0, C1, C2, C3]
fig, ax = plt.subplots(figsize=(COLWIDTH, 1.6))
x = np.arange(len(data))
w = 0.19
for k in range(4):
    vals = [100 * v[k] / v[0] for v in data.values()]
    ax.bar(x + (k - 1.5) * w, vals, w, color=cols[k], ec="black", lw=0.3, label=labels[k], zorder=3)
    if k == 3:
        for xi, v in zip(x, vals):
            ax.text(xi + 1.5 * w, v + 0.8, f"{v - 100:+.1f}", ha="center", va="bottom", fontsize=6.2)
ax.set_xticks(x)
ax.set_xticklabels(list(data.keys()))
ax.set_ylabel("AbsRel (% of DP2-H+)")
ax.set_ylim(70, 103)
ax.yaxis.grid(True, **GRID)
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=5.9, handlelength=1.0, columnspacing=0.6, handletextpad=0.3, borderpad=0.25, frameon=False)
fig.tight_layout(pad=0.2)
save(fig, "ablation")

# ---------------------------------------------------------------- focal only: grouped bars
rows = [("1.5$\\times$\ncrop", 0.337, 0.195, 0.177),
        ("2$\\times$\ncrop", 0.476, 0.248, 0.225),
        ("zoom\nseq.", 0.309, 0.319, 0.295),
        ("const.\n1.5$\\times$", 0.228, 0.331, 0.350),
        ("indoor", 0.246, 0.213, 0.118),
        ("nature", 0.799, 0.813, 1.265)]
fig, ax = plt.subplots(figsize=(COLWIDTH, 1.6))
x = np.arange(len(rows))
w = 0.26
for k, (lab, c, hatch) in enumerate([("DP2", C0, None), ("focal-only correction", C2, None), ("true focal length", "white", "////")]):
    ax.bar(x + (k - 1) * w, [r[k + 1] for r in rows], w, color=c, ec="black", lw=0.3, hatch=hatch, label=lab, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels([r[0] for r in rows], fontsize=6.6)
ax.axvline(3.5, color="0.5", lw=0.5, ls="--")
ax.text(1.5, 1.33, "ARKitScenes", ha="center", fontsize=6.8)
ax.text(4.5, 1.33, "InFlux++", ha="center", fontsize=6.8)
ax.set_ylabel("AbsRel")
ax.set_ylim(0, 1.45)
ax.yaxis.grid(True, **GRID)
ax.set_axisbelow(True)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=6.2, handlelength=1.4, borderpad=0.3)
fig.tight_layout(pad=0.2)
save(fig, "focal_only")

# ---------------------------------------------------------------- per-frame scale on the course clip
tl = list(csv.DictReader(open(DATA / "rollercoaster_branch_timeline.csv")))
f = np.array([int(r["frame"]) for r in tl])
s = np.array([float(r["scale"]) for r in tl])
fig, ax = plt.subplots(figsize=(COLWIDTH, 1.2))
ax.plot(f, s, color=C2, lw=0.8, marker="o", ms=1.8, mew=0, zorder=3)
ax.axhline(1.0, color="0.45", lw=0.5, ls="--", zorder=2)
ax.text(1, 1.025, "fallback ($s_t = 1$)", fontsize=6.4, color="0.3")
ax.set_xlim(-1, 70)
ax.set_ylim(0.9, 1.6)
ax.set_xlabel("frame")
ax.set_ylabel("scale $s_t$")
ax.yaxis.grid(True, **GRID)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.2)
save(fig, "rollercoaster_scale")
