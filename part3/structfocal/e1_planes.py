"""E1 v2 (part3/structfocal-plan.md, section 10): do the right angles in a dataset's GT geometry recover its GT focal?

Works on any dataset that gives metric 3D points in the camera frame plus the GT focal fx (fy is folded in by
rescaling Y, so a single unknown f remains). Per frame:
  1. big planes by sequential RANSAC on the metric points (at GT focal), threshold max(1 cm, 1 % depth);
  2. each plane refit by least squares in q-space, q = (fx X, fx Y, Z) = ((u-cx) Z, (v-cy) Z, Z);
     a plane m.q = 1 has normal ~ (m1, m2, m3 / f) at a candidate focal f (structfocal.py docstring);
  3. every plane pair gives
       - its angle at the GT focal (a geometry check: true right angles must read ~90 deg), and
       - the closed-form focal that makes it exactly 90 deg, f^2 = -m3 m3' / (m1 m1' + m2 m2').
Per clip:
  - geometry check: median angle of near-orthogonal pairs (70-90 deg at GT focal), share within 2 deg of 90;
  - focal recovery as the method would run it (GT focal unknown): start from a wrong f0 (x1.18 = Depth Pro 2's
    Bonn bias, and x0.85), keep pairs that read 60-90 deg at f0, weight each closed-form vote by sens^2
    (deg of pair angle per unit log f, i.e. inverse variance), take the weighted-KDE mode over log f.
"""
import numpy as np

from structfocal import aggregate

RNG = np.random.default_rng(0)


def ransac_planes(P, kmax=6, thr_abs=0.01, thr_rel=0.01, iters=300, minfrac=0.04, batch=60):
    """Sequential RANSAC on metric points P [N,3]. Returns list of (inlier index array, frac)."""
    out = []
    idx = np.arange(len(P))
    N0 = len(P)
    tol_all = np.maximum(thr_abs, thr_rel * P[:, 2])
    for _ in range(kmax):
        if len(idx) < max(300, minfrac * N0):
            break
        Pi, tol = P[idx], tol_all[idx]
        best_n, best_cnt, best_inl = None, 0, None
        for _b in range(iters // batch):
            s = RNG.integers(0, len(idx), (batch, 3))
            a, b, c = Pi[s[:, 0]], Pi[s[:, 1]], Pi[s[:, 2]]
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n, axis=1)
            good = nn > 1e-9
            n, a = n[good] / nn[good, None], a[good]
            d = -(n * a).sum(1)
            r = np.abs(Pi @ n.T + d[None])  # [N, batch]
            inl = r < tol[:, None]
            cnt = inl.sum(0)
            j = int(cnt.argmax())
            if cnt[j] > best_cnt:
                best_cnt, best_inl = int(cnt[j]), inl[:, j]
        if best_cnt < minfrac * N0:
            break
        # one LS refinement of the plane in metric space, then re-collect inliers
        Q = Pi[best_inl]
        c0 = Q.mean(0)
        n = np.linalg.svd(Q - c0, full_matrices=False)[2][-1]
        inl = np.abs((Pi - c0) @ n) < tol
        if inl.sum() < minfrac * N0:
            break
        out.append((idx[inl], inl.sum() / N0))
        idx = idx[~inl]
    return out


def qplane(q):
    """LS plane m.q = 1 in q-space (planes never pass through the camera centre)."""
    return np.linalg.lstsq(q, np.ones(len(q)), rcond=None)[0]


def unit(m, f):
    n = np.array([m[0], m[1], m[2] / f])
    return n / np.linalg.norm(n)


def pair_angle(mi, mj, f):
    return float(np.degrees(np.arccos(np.clip(abs(unit(mi, f) @ unit(mj, f)), 0, 1))))


def frame_planes(P, fx, fy, max_pts=30000, **kw):
    """P: [N,3] metric camera-frame points. Returns list of (m, frac, alpha_deg at GT)."""
    if len(P) > max_pts:
        P = P[RNG.choice(len(P), max_pts, replace=False)]
    if len(P) < 500:
        return []
    # q = (fx X, fx Y, Z): fy is folded in by resampling rows to square pixels at focal fx (known aspect ratio)
    q = np.stack([fx * P[:, 0], fx * P[:, 1], P[:, 2]], 1)
    pl = []
    for ix, fr in ransac_planes(P, **kw):
        m = qplane(q[ix])
        a = float(np.degrees(np.arccos(min(abs(unit(m, fx)[2]), 1.0))))
        pl.append((m, float(fr), a))
    return pl


def pairs_from_planes(planes, f_gt, f0s):
    """All plane pairs of a frame: angle at GT, closed-form f, and the votes as seen from each start f0."""
    rows = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            (mi, ai, al_i), (mj, aj, al_j) = planes[i], planes[j]
            den = mi[0] * mj[0] + mi[1] * mj[1]
            r = -mi[2] * mj[2] / den if den != 0 else -1
            f = float(np.sqrt(r)) if r > 0 else None
            e = 0.01
            sens = None
            if f is not None:
                # signed angle (no abs): the folded |cos| angle has a kink at 90 deg and zero central difference
                th = [np.degrees(np.arccos(np.clip(unit(mi, f * s) @ unit(mj, f * s), -1, 1)))
                      for s in (np.exp(-e), np.exp(e))]
                sens = abs(th[1] - th[0]) / (2 * e)
            rows.append(dict(ang_gt=pair_angle(mi, mj, f_gt), f=f, sens=sens, a1=al_i, a2=al_j,
                             frac=(ai, aj), ang_f0={str(k): pair_angle(mi, mj, k) for k in f0s}))
    return rows


def summarize(name, f_gt, rows, n_frames, f0_ratios=(1.18, 0.85), ortho_lo=70.0, min_sens=20.0,
              fmin=0.5, fmax=2.0):
    ortho = np.array([r["ang_gt"] for r in rows if r["ang_gt"] >= ortho_lo])
    out = dict(clip=name, f_gt=f_gt, frames=n_frames, pairs=len(rows), ortho_pairs=int(len(ortho)),
               ortho_angle_median=float(np.median(ortho)) if len(ortho) else None,
               ortho_within2=float((ortho >= 88).mean()) if len(ortho) else None)
    # pairs that carry focal information (would be used by the method)
    inf = [r for r in rows if r["f"] is not None and r["sens"] is not None and r["sens"] >= min_sens
           and r["ang_gt"] >= ortho_lo]
    out["informative_pairs"] = len(inf)
    out["informative_angle_median"] = float(np.median([r["ang_gt"] for r in inf])) if inf else None
    for k in f0_ratios:
        f0 = f_gt * k
        votes = [dict(f=r["f"], w=r["sens"] ** 2 * np.sqrt(r["frac"][0] * r["frac"][1]) / 1e4)
                 for r in rows if r["f"] is not None and r["sens"] is not None and r["sens"] >= min_sens
                 and r["ang_f0"][str(f0)] >= 60 and fmin * f0 <= r["f"] <= fmax * f0]
        f, info = aggregate(votes, f0)
        out[f"f_struct_x{k}"] = f
        out[f"err_pct_x{k}"] = None if f is None else 100 * (f / f_gt - 1)
        out[f"votes_x{k}"] = info["n_votes"]
        out[f"fwhm_pct_x{k}"] = info.get("fwhm_pct")
        out[f"share5_x{k}"] = info.get("share_5pct")  # vote weight within +-5% of the mode (consistency)
    return out


def run_clip(name, f_gt, fy, frames, f0_ratios=(1.18, 0.85), **kw):
    """frames: iterable of metric camera-frame point arrays [N,3]."""
    f0s = [f_gt * k for k in f0_ratios]
    rows, n = [], 0
    for P in frames:
        n += 1
        pl = frame_planes(P, f_gt, fy, **kw)
        for r in pairs_from_planes(pl, f_gt, f0s):
            r["t"] = n - 1
            rows.append(r)
    return summarize(name, f_gt, rows, n, f0_ratios), rows
