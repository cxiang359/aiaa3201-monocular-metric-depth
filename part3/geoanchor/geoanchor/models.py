"""GeoAnchor focal module (pure PyTorch; reads features only, Depth Pro 2 stays frozen outside).

Mode V (ordinary video / single image, design doc 2.1): per-frame encoder -> (alpha, beta, c, logit w, log sigma)
per frame; Delta_t = alpha_t * lr_s + beta_t * lr_vp + c_t (anchors masked by their has-flags); clip
Delta = sum_t softmax(w)_t Delta_t, log sigma = s0 + sum_t softmax(w)_t log sigma_t. One focal per clip, so the
within-clip temporal metrics are those of Depth Pro 2 by construction.

Mode Z (known zoom sequences): EdgeEncoder + lsq.solve_lsq give per-frame focals (see lsq.py).

init="dp2" (default, decided 2026-12-08): the output layer is zero, so Delta = 0 and the module starts as Depth Pro 2.
init="struct": alpha starts at 1 (= un-debiased StructFocal), an ablation.
bound (stage 1b): clamp the clip correction to [min(0, b*evidence), max(0, b*evidence)].
"""
import math

import torch
import torch.nn as nn


class Standardize(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-3))

    def forward(self, x):
        return (x - self.mu) / self.sd


class GeoAnchorV(nn.Module):
    def __init__(self, df, dc, de=248, hid=128, depth=2, use_e=True, use_vp=True, init="dp2", dropout=0.1,
                 sigma0=0.1, pool="weighted", bound=None):
        super().__init__()
        self.use_e, self.use_vp, self.pool, self.bound = use_e, use_vp, pool, bound
        self.nf, self.nc = Standardize(df), Standardize(dc)
        de_out = 32 if use_e else 0
        if use_e:
            self.ne = Standardize(de)
            self.e_proj = nn.Sequential(nn.Linear(de, de_out), nn.GELU())
        layers, d = [], df + dc + de_out
        for _ in range(depth):
            layers += [nn.Linear(d, hid), nn.GELU(), nn.Dropout(dropout)]
            d = hid
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(hid, 5)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if init == "struct":
            with torch.no_grad():
                self.head.bias[0] = 1.0
        self.s0 = nn.Parameter(torch.tensor(math.log(sigma0)))

    def fit_norm(self, xf, mask, xc, e):
        self.nf.fit(xf[mask])
        self.nc.fit(xc)
        if self.use_e:
            self.ne.fit(e[mask])

    def forward(self, xf, mask, xc, e, anchors):
        """xf [B,T,DF], mask [B,T] bool, xc [B,DC], e [B,T,DE], anchors [B,4] = lr_s, lr_vp, has_s, has_vp."""
        B, T, _ = xf.shape
        parts = [self.nf(xf), self.nc(xc)[:, None].expand(B, T, -1)]
        if self.use_e:
            parts.append(self.e_proj(self.ne(e)))
        o = self.head(self.mlp(torch.cat(parts, -1)))
        alpha, beta, c, lw, ls = o.unbind(-1)
        lr_s = (anchors[:, 0] * anchors[:, 2])[:, None]
        lr_v = (anchors[:, 1] * anchors[:, 3])[:, None] if self.use_vp else torch.zeros_like(lr_s)
        d_t = alpha * lr_s + beta * lr_v + c
        if self.pool == "mean":
            lw = torch.zeros_like(lw)
        w = torch.softmax(lw.masked_fill(~mask, -1e9), -1)
        delta = (w * d_t).sum(-1)
        if self.bound is not None:
            # evidence bound (stage 1b): the correction stays between 0 and `bound` times the geometric evidence
            # (structure / VP clip modes); no evidence -> no correction. bound 1.5 ~ the debias factor 1/gamma ~ 1.26.
            ev = torch.stack([lr_s[:, 0], lr_v[:, 0]], -1)
            lo = (self.bound * ev.min(-1).values).clamp(max=0)
            hi = (self.bound * ev.max(-1).values).clamp(min=0)
            delta = torch.maximum(torch.minimum(delta, hi), lo)
        log_sigma = self.s0 + (w * ls).sum(-1)
        aux = dict(alpha=(w * alpha).sum(-1), beta=(w * beta).sum(-1), c=(w * c).sum(-1))
        return delta, log_sigma.exp(), aux


class EdgeEncoder(nn.Module):
    """Mode Z: edge features (log s, inliers, inlier ratio, residual, rotation, source one-hot) -> w_ij, b_ij."""

    def __init__(self, dg=7, hid=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dg, hid), nn.GELU(), nn.Linear(hid, 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, g):
        o = self.mlp(g)
        return nn.functional.softplus(o[..., 0] + 2.0) + 1e-6, o[..., 1]
