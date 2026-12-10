"""Shared style for all report figures: palette, fonts, panels, icons and image crops."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "fig"
DATA = HERE / "data"

# Palette: one strong and one light tone per role.
BLUE, BLUE_L = "#3B6FB6", "#E3ECF8"      # ours / Consensus Scale
PEACH, PEACH_L = "#D9773F", "#FCEBDD"    # invalid-pixel handling / warnings
GREEN, GREEN_L = "#4E9A5F", "#E3F2E6"    # MA-Student / focal cue
PURPLE, PURPLE_L = "#8A63B5", "#EEE7F6"  # MoGe-2 / depth cue
GRAY, GRAY_L = "#5F6670", "#F1F2F4"      # frozen models / baselines
RED = "#C0392B"
INK = "#1F2933"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.3,
    "axes.edgecolor": "#9AA1AA",
    "axes.linewidth": 0.6,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

TEXTWIDTH = 6.875   # CVPR text width (in)
COLWIDTH = 3.25     # CVPR column width (in)


def panel(ax, x, y, w, h, title=None, color=BLUE, fill=BLUE_L, dashed=True, title_size=7.2, pad=0.6, lw=0.9):
    """Rounded, optionally dashed module panel with a coloured bold title on its top edge."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad}",
                       fc=fill, ec=color, lw=lw, ls=(0, (4, 2.5)) if dashed else "-", zorder=0.5)
    ax.add_patch(p)
    if title:
        ax.text(x + w / 2, y + h - 0.5, title, ha="center", va="top", color=color,
                fontsize=title_size, fontweight="bold", zorder=5)
    return p


def box(ax, x, y, w, h, text="", fc="white", ec=GRAY, lw=0.8, fs=6.5, color=INK, bold=False, r=0.5, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", zorder=z + 1, linespacing=1.15)


def trapezoid(ax, x, y, w, h, fc, ec, text="", fs=6.3, z=3):
    """Encoder-style trapezoid (wide on the left, narrow on the right)."""
    s = h * 0.18
    ax.add_patch(Polygon([(x, y), (x + w, y + s), (x + w, y + h - s), (x, y + h)], closed=True,
                         fc=fc, ec=ec, lw=0.8, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=z + 1,
                fontweight="bold", color=INK, linespacing=1.1)


def arrow(ax, p0, p1, color=INK, lw=0.8, ls="-", rad=0.0, head=4.5, z=2):
    a = FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head/10:.2f},head_width={head/16:.2f}",
                        mutation_scale=10, color=color, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def frozen(ax, x, y, fs=7):
    ax.text(x, y, "❄", color="#3FA7D6", fontsize=fs, ha="center", va="center", zorder=6)


def image(ax, img, x, y, w, h, border=GRAY, lw=0.6, z=3):
    ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=z, interpolation="lanczos")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=lw, zorder=z + 0.1))


def canvas(width, height, xlim, ylim):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def read_rgb(path):
    import matplotlib.image as mpimg
    im = mpimg.imread(str(path))
    if im.dtype != np.float32 and im.max() > 1:
        im = im / 255.0
    return im[..., :3]


def trim(im, x0, y0, x1, y1, thr=0.96):
    """Crop a region, then trim near-white borders."""
    sub = im[y0:y1, x0:x1]
    mask = (sub < thr).any(axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return sub
    return sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def depth_icon(seed=0, cmap="Spectral", n=64):
    """Schematic depth tile for diagrams (not a prediction)."""
    yy, xx = np.mgrid[0:1:n * 1j, 0:1:n * 1j]
    rng = np.random.default_rng(seed)
    z = 0.75 * yy + 0.15 * np.sin(3 * xx + rng.uniform(0, 3)) + 0.25 * np.exp(-((xx - .55) ** 2 + (yy - .7) ** 2) / .03)
    z = (z - z.min()) / (z.max() - z.min())
    return plt.get_cmap(cmap)(z)[..., :3]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(HERE / f"preview_{name}.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
    plt.close(fig)
