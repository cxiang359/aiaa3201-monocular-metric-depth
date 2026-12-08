"""Feature vectors from a geo npz (precompute/geo_features.py), for any subset of the clip's frames.

Everything is relative to the clip focal f0 (Depth Pro 2's), so the model predicts Delta = log f - log f0 and the
target is y = log f_gt - log f0. Missing evidence is encoded as 0 plus a has-flag.

Per frame  (DF): log(f_frame/f0); frame struct mode lr, has, log1p n; frame VP mode, has, log1p n; plane stats
                 (n_planes, plane_frac, res_med, res_p90, log1p pairs, log1p votes, valid_frac, has_res);
                 log1p segments, VPs, finite VPs.
Per clip   (DC): struct (wide range) mode lr_s, has, log1p n, log1p wsum, fwhm, share5; R0 mode and has; VP mode
                 lr_vp, has, log1p n, fwhm, share5; disagreement lr_vp - lr_s; spread / coverage of frame modes;
                 median plane residual; log(f0/W), H/W, log T, mean and std of log(f_frame/f0); struct KDE (32 bins)
                 and VP KDE (16 bins) over log(f/f0) in +-log 3.
Anchors        : lr_s, lr_vp, has_s, has_vp (used by the output parameterisation, design doc 3.2).
"""
import math

import numpy as np

from geo import _legacy  # noqa: F401
from structfocal import aggregate  # noqa: E402

SPAN = math.log(3)
NB_S, NB_V = 32, 16
DF = 1 + 3 + 3 + 8 + 3
DC = 6 + 2 + 5 + 1 + 2 + 1 + 6 + NB_S + NB_V


def _agg(v, f0, span=SPAN, ngrid=1401, lo=1 / 3, hi=3.0):
    v = v[(v[:, 1] >= lo * f0) & (v[:, 1] <= hi * f0)] if len(v) else v
    if not len(v):
        return None
    f, info = aggregate([dict(f=f, w=w) for _, f, w in v], f0, span=span, ngrid=ngrid)
    return math.log(f / f0), info


def _hist(v, f0, nb):
    if not len(v):
        return np.zeros(nb)
    c = np.linspace(-SPAN, SPAN, nb)
    bw = 2 * SPAN / (nb - 1)
    lf = np.log(v[:, 1] / f0)
    d = (v[:, 2][None] * np.exp(-0.5 * ((c[:, None] - lf[None]) / bw) ** 2)).sum(1)
    return d / max(d.sum(), 1e-12)


def _mode_feats(a):
    if a is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    lr, info = a
    return [lr, 1.0, math.log1p(info["n_votes"]), math.log1p(info["w_sum"]), info["fwhm_pct"] / 100, info["share_5pct"]]


def clip_features(g, idx=None):
    """g: dict-like of a geo npz; idx: frame indices (default all). Returns dict of arrays."""
    T = int(g["T"])
    idx = np.arange(T) if idx is None else np.asarray(idx)
    f0, W, H = float(g["f0"]), float(g["W"]), float(g["H"])
    sv, vv, fs, vs = g["sv"], g["vv"], g["fs"], g["vs"]
    sv = sv[np.isin(sv[:, 0], idx)] if len(sv) else sv
    vv = vv[np.isin(vv[:, 0], idx)] if len(vv) else vv
    lff = np.log(g["f_frame"][idx] / f0)
    xf, frame_lr = [], []
    for k, t in enumerate(idx):
        a = _agg(sv[sv[:, 0] == t] if len(sv) else sv, f0, ngrid=351)
        b = _agg(vv[vv[:, 0] == t] if len(vv) else vv, f0, ngrid=351)
        if a is not None:
            frame_lr.append(a[0])
        st = fs[t]
        has_res = float(np.isfinite(st[2]))
        xf.append([lff[k],
                   *(_mode_feats(a)[:2]), math.log1p(0 if a is None else a[1]["n_votes"]),
                   *(_mode_feats(b)[:2]), math.log1p(0 if b is None else b[1]["n_votes"]),
                   st[0], st[1], np.nan_to_num(st[2]) * 10, np.nan_to_num(st[3]) * 10, math.log1p(st[4]),
                   math.log1p(st[5]), st[6], has_res,
                   math.log1p(vs[t][0]), vs[t][1], vs[t][2]])
    s_wide = _agg(sv, f0)
    r0 = _agg(sv, f0, span=0.7, lo=0.5, hi=2.0)
    v_all = _agg(vv, f0)
    ms, mv = _mode_feats(s_wide), _mode_feats(v_all)
    res = fs[idx, 2]
    res = res[np.isfinite(res)]
    xc = [*ms, r0[0] if r0 else 0.0, float(r0 is not None),
          mv[0], mv[1], mv[2], mv[4], mv[5],
          (mv[0] - ms[0]) if (ms[1] and mv[1]) else 0.0,
          float(np.std(frame_lr)) if len(frame_lr) > 1 else 0.0, len(frame_lr) / len(idx),
          float(np.median(res)) * 10 if len(res) else 0.0,
          math.log(f0 / W), H / W, math.log(len(idx)), float(lff.mean()), float(lff.std()), float(len(res) > 0),
          *_hist(sv, f0, NB_S), *_hist(vv, f0, NB_V)]
    y = math.log(float(np.median(g["f_gt"][idx])) / f0) if np.all(np.isfinite(g["f_gt"][idx])) else np.nan
    out = dict(xf=np.array(xf, np.float32), xc=np.array(xc, np.float32), e=g["e"][idx].astype(np.float32),
               anchors=np.array([ms[0], mv[0], ms[1], mv[1]], np.float32), y=np.float32(y), T=len(idx),
               r0=np.float32(r0[0] if r0 else 0.0), has_r0=float(r0 is not None))
    assert out["xf"].shape[1] == DF and out["xc"].shape[0] == DC, (out["xf"].shape, out["xc"].shape)
    return out
