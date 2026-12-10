"""Figure: Parts 1-2 at a glance (stereo, frame-wise vs video, NYU scale diagnosis)."""
import csv
import json
import numpy as np
from style import *

stereo = read_rgb(FIG / "stereo_Adirondack.png")
st_rgb = trim(stereo, 3, 76, 560, 460)
st_disp = trim(stereo, 1690, 108, 2248, 494)
st_depth = trim(stereo, 3, 652, 560, 1038)

sbs = read_rgb(FIG / "sbs_frame43.png")
rc = [sbs[40:358, 640 * i + 2:640 * (i + 1) - 2] for i in range(3)]

fc = json.load(open(DATA / "flicker_curves.json"))
da2 = np.array(fc["DA V2-S (frame-wise)"]["log_scale"], dtype=float)
vda = np.array(fc["VDA-S (video)"]["log_scale"], dtype=float)

scales = np.array([float(r["image_scale"]) for r in csv.DictReader(open(DATA / "nyu_dev_fit_per_image.csv", encoding="utf-8-sig"))])

fig, ax = canvas(TEXTWIDTH, 2.05, (0, 140), (0, 41))

# ---------------- (a) stereo ----------------
panel(ax, 0.5, 0.5, 37, 40, "(a) Stereo (Part 1)", color=GREEN, fill=GREEN_L, title_size=6.8)
w, h = 17, 11.6
image(ax, st_rgb, 2, 24.5, w, h, border=GREEN)
image(ax, st_disp, 19.5, 24.5, w, h, border=GREEN)
ax.text(10.5, 23.6, "left image", ha="center", va="top", fontsize=5.6)
ax.text(28, 23.6, "SGBM disparity $d$", ha="center", va="top", fontsize=5.6)
image(ax, st_depth, 2, 5.5, w, h, border=GREEN)
ax.text(10.5, 4.6, "metric depth (m)", ha="center", va="top", fontsize=5.6)
ax.text(28, 15.0, r"$Z=\dfrac{f\,B}{d+d_{\mathrm{offs}}}$", ha="center", va="center", fontsize=8.2)
ax.text(28, 7.6, "MAE 1.97 px\n75.98% valid", ha="center", va="center", fontsize=5.8, color=GREEN, fontweight="bold")
arrow(ax, (28, 24.3), (28, 19.3), color=GREEN, lw=0.6)
arrow(ax, (21.8, 13.0), (19.2, 11.5), color=GREEN, lw=0.6)

# ---------------- (b) frame-wise vs video ----------------
panel(ax, 39, 0.5, 58, 40, "(b) Frame-wise vs. video depth (Parts 1-2)", color=PURPLE, fill=PURPLE_L, title_size=6.8)
titles = ["RGB (frame 43)", "DA V2-S, frame-wise", "VDA-S, video"]
for i, (im, t) in enumerate(zip(rc, titles)):
    image(ax, im, 40.8 + 18.6 * i, 24.0, 17.6, 9.6, border=PURPLE)
    ax.text(49.6 + 18.6 * i, 34.6, t, ha="center", va="bottom", fontsize=5.6)
ins = fig.add_axes([(45.5) / 140, 4.2 / 41, 50.0 / 140, 14.4 / 41])
fr = np.arange(len(da2))
for a, b in [(24, 31), (46, 53), (68, 69)]:
    ins.axvspan(a - 0.5, b + 0.5, color="#D9D2E9", lw=0, alpha=0.7)
ins.plot(fr, 100 * da2, color=PURPLE, lw=0.9, label="DA V2-S: 1.80%/frame")
ins.plot(fr, 100 * vda, color=BLUE, lw=0.9, label="VDA-S: 0.48%/frame")
ins.axhline(0, color=GRAY, lw=0.4)
ins.set_xlim(0, 69)
ins.set_ylabel("scale change (%)", fontsize=5.6, labelpad=1)
ins.set_xlabel("frame", fontsize=5.6, labelpad=0)
ins.tick_params(labelsize=5.2, length=2, pad=1)
from matplotlib.patches import Patch
hs, ls = ins.get_legend_handles_labels()
ins.legend(hs + [Patch(color="#D9D2E9")], ls + ["window seams"], loc="lower left", bbox_to_anchor=(0, 1.0),
           frameon=False, fontsize=5.0, ncol=3, handlelength=1.2, borderaxespad=0.1, columnspacing=0.8)
ins.set_ylim(-6.5, 4.2)
ins.patch.set_alpha(0)

# ---------------- (c) NYU scale diagnosis ----------------
panel(ax, 98.5, 0.5, 41, 40, "(c) NYU metric scale (Part 2)", color=BLUE, fill=BLUE_L, title_size=6.8)
hx = fig.add_axes([107.0 / 140, 9.5 / 41, 30.5 / 140, 24.0 / 41])
hx.hist(scales, bins=np.arange(0.6, 1.56, 0.025), color=BLUE_L, ec=BLUE, lw=0.4)
hx.axvline(1.0, color=GRAY, lw=0.8, ls="--")
hx.axvline(0.96993, color=PEACH, lw=1.1)
q1, q3 = np.percentile(scales, [25, 75])
hx.axvspan(q1, q3, color=BLUE, alpha=0.12, lw=0)
hx.text(1.03, hx.get_ylim()[1] * 0.80, f"IQR {q1:.3f}-{q3:.3f}\ncrosses 1", fontsize=5.0, color=BLUE)
hx.text(0.62, hx.get_ylim()[1] * 0.80, "global $s$=0.970", fontsize=5.0, color=PEACH)
hx.set_xlabel("per-image scale needed by UniDepthV2-S", fontsize=5.6, labelpad=1)
hx.set_ylabel("images", fontsize=5.6, labelpad=1)
hx.tick_params(labelsize=5.2, length=2, pad=1)
hx.set_xlim(0.6, 1.55)
hx.patch.set_alpha(0)
ax.text(119, 3.2, "global $s$: AbsRel 0.1109 $\\rightarrow$ 0.1032 ($-$6.96%)", ha="center", fontsize=5.5, color=INK)
save(fig, "baselines")
