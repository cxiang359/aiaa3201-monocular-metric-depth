"""Mode Z absolute-relative focal fusion (plan sections 3, 7, 8). Pure PyTorch on the Z store; no labels in forward.

Unknowns x_t = log(f_t / W). Absolute prior a_t = candidate-weighted mean of the valid anchors (dp2, ft2, struct, vp);
relative edges x_j - x_i = l_ij + b_ij from registration. Solved with geoanchor.lsq.solve_lsq:
    min sum_t w_t (x_t - a_t)^2 + eta sum_ij w_ij (x_j - x_i - l_ij - b_ij)^2
- training-free (TF) weights from frozen heuristics (`heuristic_weights`);
- learned variants multiply the heuristic weights by bounded exp(residual) from small MLPs (zero-initialised, so a
  learned model starts exactly at its TF configuration);
- robust IRLS (Huber on edge residuals, weights detached) optional;
- `zoomanchor_e6`: exact re-implementation of E6 (widest-frame anchor, hard replacement, gate 1.2) for baselines.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from geoanchor.lsq import solve_lsq

K_ANCH = 4  # dp2, ft2, struct, vp
ANCHOR_SETS = dict(A1=(1, 0, 0, 0), A2=(0, 1, 0, 0), A3=(1, 0, 1, 1), A4=(1, 1, 1, 1))


def heuristic_weights(b, cfg):
    """b: batch dict of the Z store. Returns cand_w [B,T,K], unary_w [B,T], edge_w [B,E] (TF, no learning).

    TF-1: uniform candidates within the anchor set, unary 1, edges 1.
    TF-2: geometry confidence for struct / vp candidates and for the unary weight.
    TF-3: TF-2 + registration confidence for edges: inlier ratio * exp(-resid / tau).
    """
    st = b["stats"]  # [B,T,F] see mode_z_features.FRAME_STATS
    use = torch.tensor(ANCHOR_SETS[cfg["anchors"]], dtype=st.dtype, device=st.device)
    cand = b["amask"].to(st.dtype) * use
    if cfg["tf"] >= 2:
        conf_s = (torch.expm1(st[..., 0]) / 20).clamp(max=1) * st[..., 3]   # votes / 20 (capped) * share within 5 %
        conf_v = (torch.expm1(st[..., 9]) / 4).clamp(max=1) * st[..., 11]
        geo = torch.stack([torch.ones_like(conf_s), torch.ones_like(conf_s), conf_s, conf_v], -1)
        cand = cand * geo
        unary = 1 + cfg.get("lam_geo", 1.0) * (cand[..., 2:] .sum(-1))
    else:
        unary = torch.ones_like(st[..., 0])
    # no candidate left (e.g. A3 with geometry missing): DP2 must stay as the minimum absolute anchor (plan 3.2)
    empty = cand.sum(-1) <= 0
    cand = torch.where(empty[..., None], torch.zeros_like(cand).index_fill(-1, torch.tensor([0], device=st.device), 1.0),
                       cand)
    es = b["edge_stats"]  # [B,E,G]: logs, inliers, ratio, resid, rot, cover, shift
    if cfg["tf"] >= 3:
        edge = es[..., 2] * torch.exp(-es[..., 3] / cfg.get("tau", 1e-3))
    else:
        edge = torch.ones_like(es[..., 0])
    return cand, unary * b["fmask"], edge * b["emask"]


def prior(anchors, cand_w, amask):
    """Weighted mean of valid anchors (invalid anchors are NaN in the store and are masked, never used as 0)."""
    w = cand_w * amask
    a = torch.where(amask, anchors, torch.zeros_like(anchors))
    return (w * a).sum(-1) / w.sum(-1).clamp_min(1e-12)


def solve(b, cand_w, unary_w, edge_w, eta, bias=None, robust=None, iters=3):
    a = prior(b["anchors"], cand_w, b["amask"])
    l = b["edge_l"] + (bias if bias is not None else 0)
    we = eta * edge_w
    x, var = solve_lsq(a, unary_w, b["edge_index"], l, we, b["fmask"], b["emask"])
    if robust:
        for _ in range(iters):
            i, j = b["edge_index"][..., 0], b["edge_index"][..., 1]
            r = (torch.gather(x, 1, j) - torch.gather(x, 1, i) - l).detach().abs()
            hw = torch.where(r <= robust, torch.ones_like(r), robust / r.clamp_min(1e-12))
            x, var = solve_lsq(a, unary_w, b["edge_index"], l, we * hw, b["fmask"], b["emask"])
    return x, var, a


def edge_residual_rms(b, x, edge_w, bias=None):
    """Weighted RMS of edge residuals after the solve (graph consistency score used by the fallback)."""
    i, j = b["edge_index"][..., 0], b["edge_index"][..., 1]
    l = b["edge_l"] + (bias if bias is not None else 0)
    r = torch.gather(x, 1, j) - torch.gather(x, 1, i) - l
    w = edge_w * b["emask"]
    return torch.sqrt((w * r ** 2).sum(-1) / w.sum(-1).clamp_min(1e-12))


def zoomanchor_e6(f_dp2, edges, n):
    """E6 exactly (e6_zoomanchor.main): edges {(i, j): log s}; returns per-frame focal (px) and adopted flags."""
    from geo import _legacy  # noqa: F401
    import e6_zoomanchor as e6
    names = list(range(n))
    edges = dict(edges)
    l = e6.solve(names, edges)
    bad = [k for k, e in edges.items() if abs(e - (l[k[1]][0] - l[k[0]][0])) > e6.RESID]
    if bad:
        for k in bad:
            edges.pop(k)
        l = e6.solve(names, edges)
    f, ad = [], []
    for u in names:
        lz, comp = l[u]
        anchor = min(comp, key=lambda v: l[v][0])
        zoom = float(np.exp(lz - l[anchor][0]))
        adopt = len(comp) > 1 and zoom >= e6.GATE
        f.append(f_dp2[anchor] * zoom if adopt else f_dp2[u])
        ad.append(adopt)
    return np.array(f), np.array(ad)


class FrameEncoderZ(nn.Module):
    """Per-frame: candidate log-weight residuals (K) and a unary log-weight residual, both zero-initialised."""

    def __init__(self, df, hid=64, dropout=0.1, clip=2.0):
        super().__init__()
        self.clip = clip
        self.mlp = nn.Sequential(nn.Linear(df, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, K_ANCH + 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, xf):
        o = self.mlp(xf).clamp(-self.clip, self.clip)
        return o[..., :K_ANCH], o[..., K_ANCH]


class EdgeEncoderZ(nn.Module):
    """Per-edge: log-weight residual (zero-init) and a bounded bias b = b_max tanh(v) (zero-init)."""

    def __init__(self, de, hid=64, dropout=0.1, clip=2.0, b_max=math.log(1.05)):
        super().__init__()
        self.clip, self.b_max = clip, b_max
        self.mlp = nn.Sequential(nn.Linear(de, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, xe):
        o = self.mlp(xe)
        return o[..., 0].clamp(-self.clip, self.clip), self.b_max * torch.tanh(o[..., 1])


class ModeZ(nn.Module):
    """Learned Mode Z. level 1: edge weights; 2: + candidate mixture and unary weights; 3: + bounded edge bias."""

    def __init__(self, df, de, tf_cfg, level=1, hid=64, dropout=0.1, b_max=math.log(1.05), eta=1.0, robust=None):
        super().__init__()
        self.tf_cfg, self.level, self.eta, self.robust = tf_cfg, level, eta, robust
        self.register_buffer("mu_f", torch.zeros(df))
        self.register_buffer("sd_f", torch.ones(df))
        self.register_buffer("mu_e", torch.zeros(de))
        self.register_buffer("sd_e", torch.ones(de))
        self.frame = FrameEncoderZ(df, hid, dropout)
        self.edge = EdgeEncoderZ(de, hid, dropout, b_max=b_max)

    def fit_norm(self, xf, fmask, xe, emask):
        f, e = xf[fmask], xe[emask]
        self.mu_f.copy_(f.mean(0))
        self.sd_f.copy_(f.std(0).clamp_min(1e-3))
        self.mu_e.copy_(e.mean(0))
        self.sd_e.copy_(e.std(0).clamp_min(1e-3))

    def forward(self, b):
        cand, unary, edge = heuristic_weights(b, self.tf_cfg)
        ue, braw = self.edge((b["xe"] - self.mu_e) / self.sd_e)
        edge = edge * torch.exp(ue)
        bias = braw * b["emask"] if self.level >= 3 else None
        if self.level >= 2:
            hk, uu = self.frame((b["xf"] - self.mu_f) / self.sd_f)
            cand = cand * torch.exp(hk)
            unary = unary * torch.exp(uu)
        x, var, a = solve(b, cand, unary * b["fmask"], edge * b["emask"], self.eta, bias, self.robust)
        return x, dict(var=var, prior=a, edge_w=edge * b["emask"], bias=bias, unary=unary)
