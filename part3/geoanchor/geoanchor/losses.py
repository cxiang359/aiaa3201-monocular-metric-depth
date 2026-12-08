"""Losses on the relative log focal (design doc section 4). err = Delta - y, err0 = -y (Depth Pro 2's own error).

L_f      smooth-L1(err), beta = log 1.05; or (stage 1b, f_type="absrel") |exp(err) - 1|
L_nll    0.5 (err.detach() / sigma)^2 + log sigma        (sigma learns the error size without moving Delta)
L_noharm relu(|err| - |err0|)                              (only active when worse than Depth Pro 2)
L_over   relu(err - log 1.03)                              (over-correction costs extra: depth too large is what
                                                            AbsRel punishes harder; check 3c)
"""
import math

import torch
import torch.nn.functional as F

BETA, OVER_M = math.log(1.05), math.log(1.03)


def geoanchor_loss(delta, sigma, y, weight=None, lam=(0.1, 1.0, 1.0), f_type="smooth_l1"):
    err, err0 = delta - y, -y
    if f_type == "absrel":  # stage 1b: |f/f_gt - 1| = AbsRel of the depth under a pure scale error
        lf = torch.expm1(err).abs()
    else:
        lf = F.smooth_l1_loss(err, torch.zeros_like(err), beta=BETA, reduction="none")
    lnll = 0.5 * (err.detach() / sigma) ** 2 + torch.log(sigma)
    lno = F.relu(err.abs() - err0.abs())
    lov = F.relu(err - OVER_M)
    tot = lf + lam[0] * lnll + lam[1] * lno + lam[2] * lov
    w = torch.ones_like(tot) if weight is None else weight
    red = lambda v: (w * v).sum() / w.sum()  # noqa: E731
    return red(tot), dict(f=red(lf).item(), nll=red(lnll).item(), noharm=red(lno).item(), over=red(lov).item())
