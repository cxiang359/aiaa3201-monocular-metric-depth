"""Figure: application panel (depth-aware background blur)."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from style import *

# ---------------------------------------------------------------- application panel
blur = read_rgb(FIG / "application_blur.png")
crops = {"rgb": trim(blur, 60, 128, 690, 575), "wh": trim(blur, 720, 126, 1350, 575),
         "we": trim(blur, 1390, 126, 2010, 575), "rh": trim(blur, 725, 630, 1345, 1075),
         "re": trim(blur, 1390, 630, 2010, 1075)}
fig, ax = canvas(TEXTWIDTH, 1.42, (0, 140), (0, 28))
iw, ih = 25, 18.8
image(ax, crops["rgb"], 0.6, 4.5, iw, ih)
ax.text(0.6 + iw / 2, 24.2, "RGB (NYU 001136)", ha="center", fontsize=6.3, fontweight="bold")
panel(ax, 27.5, 0.6, 55, 27, None, color=GRAY, fill=GRAY_L)
panel(ax, 84.3, 0.6, 55, 27, None, color=BLUE, fill=BLUE_L)
for x0, key, tag, col in [(28.8, "wh", "blur weight", GRAY), (55.6, "rh", "result", GRAY),
                          (85.6, "we", "blur weight", BLUE), (112.4, "re", "result", BLUE)]:
    image(ax, crops[key], x0, 4.5, iw, ih, border=col)
    ax.text(x0 + iw / 2, 24.2, ("DP2-H+ " if col == GRAY else "CoScale ") + tag, ha="center", fontsize=6.3,
            fontweight="bold", color=col)
ax.text(55.0, 2.2, "AbsRel 0.368: room placed too far, bed and door blurred", ha="center", fontsize=5.6, color=GRAY)
ax.text(111.8, 2.2, "AbsRel 0.056 (scale 0.771): only the far wall is blurred", ha="center", fontsize=5.6, color=BLUE)
ax.text(13.1, 2.2, "blur beyond 2.75 m", ha="center", fontsize=5.6, color=INK)
save(fig, "application")

