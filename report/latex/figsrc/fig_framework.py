"""Figure: CoScale framework (method overview)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch
from style import *

blur = read_rgb(FIG / "application_blur.png")
rgb = trim(blur, 60, 110, 690, 575)          # NYU test image 001136, RGB panel

fig, ax = canvas(TEXTWIDTH, 2.55, (0, 140), (0, 50))

# ---------------- input ----------------
image(ax, rgb, 0.5, 17, 16.5, 12.6)
ax.text(8.5, 16.3, "RGB image", ha="center", va="top", fontsize=6.6, fontweight="bold")
ax.text(8.5, 13.6, "(NYU 001136)", ha="center", va="top", fontsize=5.6, color=GRAY)

# ---------------- (a) frozen models ----------------
panel(ax, 19.5, 2, 33, 46, "Frozen foundation models", color=GRAY, fill=GRAY_L)
rows = [(35.5, "MA-Student", GREEN, GREEN_L, r"$D_S,\ f_S$", 3),
        (21.5, "Depth Pro 2-H+", BLUE, BLUE_L, r"$D_H,\ f_H$", 1),
        (7.5, "MoGe-2-L", PURPLE, PURPLE_L, r"$D_M$", 5)]
for y, name, c, cl, out, seed in rows:
    trapezoid(ax, 21.5, y, 13, 9, cl, c, name.replace("Depth Pro 2-H+", "DP2-H+"), fs=6.0)
    frozen(ax, 22.8, y + 8.0, fs=6.5)
    image(ax, depth_icon(seed), 37.5, y + 1.2, 7.2, 6.6, border=c)
    ax.text(48.6, y + 4.5, out, ha="center", va="center", fontsize=6.6, color=c)
    arrow(ax, (34.5, y + 4.5), (37.4, y + 4.5), color=c, lw=0.7)
    arrow(ax, (16.2, 23.7), (21.4, y + 4.5), color=GRAY, lw=0.7, rad=0.0)

# ---------------- (b) Consensus Scale ----------------
panel(ax, 55.5, 2, 58, 46, "Consensus Scale (CS)", color=BLUE, fill=BLUE_L)

# focal cue
box(ax, 57.5, 30, 24, 12.5, fc="white", ec=GREEN, lw=0.8)
ax.text(69.5, 41.2, "focal cue", ha="center", va="top", fontsize=6.4, fontweight="bold", color=GREEN)
for (x0, half, c) in [(60.0, 2.2, BLUE), (60.0, 3.6, GREEN)]:          # two frustums: narrow / wide FoV
    ax.add_patch(Polygon([(x0, 35.6), (x0 + 6.5, 35.6 + half), (x0 + 6.5, 35.6 - half)], closed=True,
                         fc="none", ec=c, lw=0.8, zorder=4))
ax.text(67.2, 38.6, r"$f_H$", color=BLUE, fontsize=6, va="center")
ax.text(67.2, 32.6, r"$f_S$", color=GREEN, fontsize=6, va="center")
ax.text(75.6, 35.6, r"$s_f=\dfrac{f_S}{f_H}$", ha="center", va="center", fontsize=7.2)

# depth cue: log-ratio map with 4x4 grid + histogram
box(ax, 57.5, 4, 24, 24.5, fc="white", ec=PURPLE, lw=0.8)
ax.text(69.5, 27.3, "depth cue", ha="center", va="top", fontsize=6.4, fontweight="bold", color=PURPLE)
yy, xx = np.mgrid[0:1:48j, 0:1:48j]
ratio = 0.15 + 0.05 * np.sin(5 * xx) * np.cos(4 * yy)
ratio[(xx - .3) ** 2 + (yy - .35) ** 2 < .012] = np.nan                         # an invalid / edge region
rm = plt.get_cmap("PuOr_r")(np.clip((np.nan_to_num(ratio, nan=0.15) - 0.05) / 0.25, 0, 1))[..., :3]
rm[np.isnan(ratio)] = 1.0
image(ax, rm, 59, 9.5, 10, 10, border=PURPLE)
for k in range(1, 4):
    ax.plot([59 + 2.5 * k] * 2, [9.5, 19.5], color="white", lw=0.5, zorder=4)
    ax.plot([59, 69], [9.5 + 2.5 * k] * 2, color="white", lw=0.5, zorder=4)
ax.text(64, 21.6, r"$\log\,(D_M/D_H)$ on $\Omega$", ha="center", fontsize=5.2)
ax.text(64, 7.4, r"$4{\times}4$ cells", ha="center", fontsize=5.2, color=GRAY)
hx = np.linspace(70.5, 80.5, 14)
hv = np.exp(-((np.linspace(-2, 2, 14) - 0.2) ** 2))
for i in range(13):
    ax.add_patch(FancyBboxPatch((hx[i], 11), hx[1] - hx[0] - 0.15, 7 * hv[i], boxstyle="square,pad=0",
                                fc=PURPLE_L, ec=PURPLE, lw=0.4, zorder=4))
ax.plot([75.9, 75.9], [10.5, 19.2], color=PURPLE, lw=1.0, zorder=5)
ax.text(75.9, 21.6, r"$s_d=e^{\mathrm{med}}$", ha="center", fontsize=6.0)
ax.text(75.5, 7.4, r"$c,\ m,\ g$ gates", ha="center", fontsize=5.2, color=GRAY)

# fusion on a log axis (illustrative values)
box(ax, 84, 14.5, 27.5, 28, fc="white", ec=BLUE, lw=0.8)
ax.text(97.75, 41.2, "reliability-weighted fusion", ha="center", va="top", fontsize=6.4, fontweight="bold", color=BLUE)
X = lambda v: 97.75 + 55 * np.log(v)
ax.plot([86.0, 109.5], [29.5, 29.5], color=GRAY, lw=0.6, zorder=4)
ax.text(109.5, 27.9, r"$\log s$", fontsize=5.4, color=GRAY, ha="right", va="top")
sf, sd = 0.95, 0.80
s_ = np.exp((0.5 * np.log(sf) + 0.35 * np.log(sd)) / (0.35 + 0.5 + 0.35))
for v, c, lab, dy in [(1.0, GRAY, r"$1$", -1.6), (sf, GREEN, r"$s_f$", 1.5), (sd, PURPLE, r"$s_d$", 1.5)]:
    ax.scatter([X(v)], [29.5], s=12, color=c, zorder=6, edgecolor="white", linewidth=0.4)
    ax.text(X(v), 29.5 + dy, lab, ha="center", va="bottom" if dy > 0 else "top", fontsize=6.0, color=c)
ax.scatter([X(s_)], [29.5], marker="*", s=40, color=BLUE, zorder=7, edgecolor="white", linewidth=0.3)
ax.annotate("", xy=(X(s_), 30.5), xytext=(X(s_), 35.0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.6))
ax.text(X(s_), 35.4, r"$s$", color=BLUE, fontsize=6.4, ha="center")
ax.text(97.75, 21.6, r"$s=\exp\left(\Sigma_i\, w_i\log s_i\ /\ (\alpha+\Sigma_i\, w_i)\right)$", ha="center", va="center", fontsize=5.9)
ax.text(97.75, 17.4, r"$w_f=0.5,\ w_d\propto c/(1+m+g),\ \alpha=0.35$", ha="center", va="center", fontsize=5.0, color=GRAY)

box(ax, 84, 4, 27.5, 8.2, fc=PEACH_L, ec=PEACH, lw=0.7)
ax.text(97.75, 8.1, "cues conflict ($>1.65\\times$) or unreliable\n$\\rightarrow$ fallback $s=1$", ha="center", va="center",
        fontsize=5.3, color=INK, linespacing=1.3)

# arrows into CS
arrow(ax, (52.6, 41.5), (57.4, 37.5), color=GREEN, lw=0.7)          # student -> focal
arrow(ax, (52.6, 27.0), (57.4, 34.0), color=BLUE, lw=0.7)           # H -> focal
arrow(ax, (52.6, 24.5), (57.4, 16.0), color=BLUE, lw=0.7)           # H -> depth
arrow(ax, (52.6, 12.0), (57.4, 13.0), color=PURPLE, lw=0.7)         # moge -> depth
arrow(ax, (81.6, 36.2), (83.9, 33.5), color=GREEN, lw=0.7)
arrow(ax, (81.6, 16.0), (83.9, 22.0), color=PURPLE, lw=0.7)

# ---------------- (c) invalid pixels ----------------
def holes(seed, mask_seed=7, n=40):
    t = depth_icon(seed, n=n)
    m = np.zeros((n, n), bool)
    r = np.random.default_rng(mask_seed)
    for _ in range(4):
        cy, cx = r.integers(6, n - 6, 2); ry, rx = r.integers(2, 5, 2)
        m[cy - ry:cy + ry, cx - rx:cx + rx] = True
    return t, m

panel(ax, 116, 2, 23, 46, "Invalid pixels", color=PEACH, fill=PEACH_L)
tH, mH = holes(1, 7)
tS, mS = holes(3, 11)
mS[:] = False; mS[10:13, 25:29] = True                       # fewer holes
H_holes = tH.copy(); H_holes[mH] = 0.0
S_holes = tS.copy(); S_holes[mS] = 0.0

# s * D_H with holes
image(ax, H_holes, 118.2, 34.6, 8.4, 7.6, border=BLUE)
ax.text(132.4, 39.8, r"$s\cdot D_H$", ha="center", va="center", fontsize=6.6, color=BLUE)
ax.text(132.4, 36.4, "black = invalid", ha="center", va="center", fontsize=5.0, color=GRAY)
arrow(ax, (111.6, 38.4), (118.1, 38.4), color=BLUE, lw=0.9)

# validity selection: compare hole counts
box(ax, 117.8, 20.2, 19.4, 11.6, fc="white", ec=PEACH, lw=0.7)
ax.text(127.5, 30.9, "validity selection", ha="center", va="center", fontsize=5.8, color=PEACH, fontweight="bold")
image(ax, H_holes, 119.3, 22.4, 6.4, 5.8, border=BLUE)
image(ax, S_holes, 129.3, 22.4, 6.4, 5.8, border=GREEN)
ax.text(127.5, 25.3, "vs", ha="center", va="center", fontsize=5.6, color=GRAY)
ax.text(122.5, 21.4, r"$\#$holes", ha="center", va="center", fontsize=4.8, color=GRAY)
ax.text(132.5, 21.4, r"$D_S$: fewer?", ha="center", va="center", fontsize=4.8, color=GRAY)

# hole filling
box(ax, 117.8, 7.4, 19.4, 10.6, fc="white", ec=PEACH, lw=0.7)
ax.text(127.5, 17.1, "hole filling", ha="center", va="center", fontsize=5.8, color=PEACH, fontweight="bold")
image(ax, H_holes, 119.3, 8.6, 6.4, 5.8, border=BLUE)
filled = tH.copy(); filled[mH] = tS[mH]
image(ax, filled, 129.3, 8.6, 6.4, 5.8, border=BLUE)
ys, xs = np.where(mH)
for (y0, y1, x0, x1) in [(ys.min(), ys.max(), xs.min(), xs.max())]:
    pass
arrow(ax, (126.1, 11.5), (128.9, 11.5), color=GREEN, lw=0.7)
ax.text(127.5, 13.6, r"$D_S$", ha="center", va="center", fontsize=5.0, color=GREEN)

arrow(ax, (127.5, 34.5), (127.5, 31.9), color=PEACH, lw=0.8)
arrow(ax, (127.5, 20.1), (127.5, 18.1), color=PEACH, lw=0.8)
arrow(ax, (127.5, 7.3), (127.5, 5.6), color=INK, lw=0.8)
ax.text(127.5, 4.0, "metric depth (m)", ha="center", va="center", fontsize=6.0, fontweight="bold")

# legend
frozen(ax, 2.5, 6.0, fs=7)
ax.text(4.2, 6.0, "frozen, no training", fontsize=5.4, va="center")
ax.text(1.2, 2.8, "no GT, EXIF,\nintrinsics or video", fontsize=5.2, va="center", color=GRAY)
save(fig, "framework")
