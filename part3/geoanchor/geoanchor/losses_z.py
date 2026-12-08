"""Mode Z losses (plan section 8.2). x, y: [B,T] log(f/W) prediction / label; per-sequence normalisation first.

L_f   mean_t |exp(x - y) - 1|                      (AbsRel of the depth under a pure scale error)
L_seq mean_(i<j) |(x_j - x_i) - (y_j - y_i)|       (all frame pairs; keeps true zoom changes, no smoothing)
L_nh  mean_t relu(e_t - e0_t), e = |exp(x-y)-1|, e0 from the per-frame DP2 anchor (the protected reference)
L_edge mean_ij Huber(l_ij + b_ij - (y_j - y_i), delta = log 1.02)   (level 3 only)
L_b   mean_ij b_ij^2                                                 (level 3 only)
"""
import math

import torch
import torch.nn.functional as F

DELTA_EDGE = math.log(1.02)


def seq_mean(v, m):
    m = m.to(v.dtype)
    return (v * m).sum(-1) / m.sum(-1).clamp_min(1)


def mode_z_loss(x, b, aux, w=(1.0, 0.5, 1.0, 0.2, 0.1), level=1):
    y, fm = b["gt"], b["fmask"]
    e = torch.expm1(x - y).abs()
    e0 = torch.expm1(b["anchors"][..., 0] - y).abs()
    lf = seq_mean(e, fm)
    lnh = seq_mean(F.relu(e - e0), fm)
    d = (x[:, :, None] - x[:, None, :]) - (y[:, :, None] - y[:, None, :])
    pm = fm[:, :, None] & fm[:, None, :] & torch.triu(torch.ones_like(d, dtype=torch.bool), 1)
    lseq = (d.abs() * pm).sum((1, 2)) / pm.sum((1, 2)).clamp_min(1)
    tot = w[0] * lf + w[1] * lseq + w[2] * lnh
    parts = dict(f=lf.mean().item(), seq=lseq.mean().item(), nh=lnh.mean().item())
    if level >= 3 and aux.get("bias") is not None:
        i, j = b["edge_index"][..., 0], b["edge_index"][..., 1]
        dy = torch.gather(y, 1, j) - torch.gather(y, 1, i)
        r = b["edge_l"] + aux["bias"] - dy
        le = seq_mean(F.huber_loss(r, torch.zeros_like(r), delta=DELTA_EDGE, reduction="none") / DELTA_EDGE, b["emask"])
        lb = seq_mean(aux["bias"] ** 2, b["emask"])
        tot = tot + w[3] * le + w[4] * lb
        parts.update(edge=le.mean().item(), bias=lb.mean().item())
    return tot.mean(), parts
