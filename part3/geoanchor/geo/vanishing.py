"""Vanishing-point focal votes from an RGB array (check 4's method, `check4_vanishing.frame_votes`, minus its file
loading and cropping: the caller passes the already cropped / resized frame)."""
import math

import cv2
import numpy as np

from . import _legacy  # noqa: F401
import check4_vanishing as c4  # noqa: E402


def vp_votes(rgb, f0):
    """rgb uint8 [H, W, 3] of the frame as Depth Pro 2 saw it; f0 in its pixels. Same constants and seed as check 4."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    H, W = g.shape
    sc = min(1.0, c4.MAXSIDE / max(H, W))
    if sc < 1.0:
        g = cv2.resize(g, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA)
    h, w = g.shape
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    diag = math.hypot(w, h)
    L = c4.segments(g)
    rng = np.random.default_rng(0)
    vps = c4.vanishing_points(L, c, diag, rng) if len(L) >= c4.MINSEG else []
    fin = [(v[:2] / v[2], s, n) for v, s, n in vps if abs(v[2]) > 1e-9 and np.linalg.norm(v[:2] / v[2]) <= c4.FAR * diag]
    votes = []
    for i in range(len(fin)):
        for j in range(i + 1, len(fin)):
            f2 = -float(np.dot(fin[i][0], fin[j][0]))
            if f2 <= 0:
                continue
            f = math.sqrt(f2) / sc
            if f0 / 3 <= f <= 3 * f0:
                votes.append((f, min(fin[i][1], fin[j][1]) / sc))
    return votes, (len(L), len(vps), len(fin))
