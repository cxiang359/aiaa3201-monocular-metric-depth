"""StructFocal on Depth Pro 2's inverse depth, keeping every vote and per-frame plane statistics.

`clip_struct` runs exactly the same planes / pairs / RNG sequence as `e0_struct.struct_focal` (seed 0, frames in
order), so the R0 focal recomputed from the stored votes equals the frozen E2 / E3v result (tests/test_geo_wrappers).
Differences: votes are kept in the wide range [f0/3, 3 f0] with their frame index (R0 = the [0.5, 2] f0 subset), and
each plane's q-space fit residual is recorded (shape-error feature n_t, design doc 3.1).
"""
import math

import numpy as np

from . import _legacy  # noqa: F401
import e1_planes  # noqa: E402
from structfocal import aggregate  # noqa: E402

MIN_SENS = 20.0
R0_RANGE = (0.5, 2.0, 0.7)        # vote range (x f0) and KDE span of the frozen R0 / E2 setting
WIDE_RANGE = (1 / 3, 3.0, math.log(3))


def frame_planes_res(P, fx, max_pts=30000):
    """e1_planes.frame_planes (identical RNG use) plus the RMS q-space residual |m.q - 1| of each plane."""
    if len(P) > max_pts:
        P = P[e1_planes.RNG.choice(len(P), max_pts, replace=False)]
    if len(P) < 500:
        return [], []
    q = np.stack([fx * P[:, 0], fx * P[:, 1], P[:, 2]], 1)
    pl, res = [], []
    for ix, fr in e1_planes.ransac_planes(P):
        m = e1_planes.qplane(q[ix])
        a = float(np.degrees(np.arccos(min(abs(e1_planes.unit(m, fx)[2]), 1.0))))
        pl.append((m, float(fr), a))
        res.append(float(np.sqrt(np.mean((q[ix] @ m - 1.0) ** 2))))
    return pl, res


def clip_struct(inv, s, W, H, f0):
    """inv [T, h, w] strided inverse depth; f0 the clip focal. Returns dict of votes and per-frame statistics."""
    e1_planes.RNG = np.random.default_rng(0)
    v, u = np.mgrid[0:inv.shape[1], 0:inv.shape[2]].astype(np.float64) * s
    cx, cy = (W - 1) / 2, (H - 1) / 2
    votes, fstats = [], []
    for t, x in enumerate(inv):
        x = x.astype(np.float64)
        z = f0 / (W * np.maximum(x, 1e-8))
        ok = np.isfinite(z) & (x > 0) & (z > 0.1) & (z < 60)
        P = np.stack([(u[ok] - cx) * z[ok] / f0, (v[ok] - cy) * z[ok] / f0, z[ok]], 1)
        pl, res = frame_planes_res(P, f0)
        rows = e1_planes.pairs_from_planes(pl, f0, [f0])
        n_inf = 0
        for r in rows:
            if r["f"] is None or r["sens"] is None or r["sens"] < MIN_SENS or r["ang_f0"][str(f0)] < 60:
                continue
            if not (WIDE_RANGE[0] * f0 <= r["f"] <= WIDE_RANGE[1] * f0):
                continue
            n_inf += 1
            votes.append((t, r["f"], r["sens"] ** 2 * np.sqrt(r["frac"][0] * r["frac"][1]) / 1e4))
        fstats.append((len(pl), sum(p[1] for p in pl), float(np.median(res)) if res else np.nan,
                       float(np.percentile(res, 90)) if res else np.nan, len(rows), n_inf, float(ok.mean())))
    return dict(votes=np.array(votes, np.float64).reshape(-1, 3), fstats=np.array(fstats, np.float64))


FSTATS = ("n_planes", "plane_frac", "res_med", "res_p90", "n_pairs", "n_votes", "valid_frac")


def select(votes, f0, rng=R0_RANGE, frames=None):
    """Votes (list of dicts for aggregate) inside rng x f0, optionally only from the given frame indices."""
    lo, hi, _ = rng
    m = (votes[:, 1] >= lo * f0) & (votes[:, 1] <= hi * f0)
    if frames is not None:
        m &= np.isin(votes[:, 0], frames)
    return [dict(f=f, w=w) for f, w in votes[m, 1:]]


def r0_focal(votes, f0, frames=None):
    """The frozen R0 structural focal (None if no vote)."""
    return aggregate(select(votes, f0, R0_RANGE, frames), f0, span=R0_RANGE[2])[0]
