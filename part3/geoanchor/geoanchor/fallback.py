"""Inference-time fallback (design doc 3.6): adopt the module's focal only when the correction is significant and
the module is confident; otherwise return Depth Pro 2's focal object itself (bit-identical depth).

Thresholds come from calibrate.py (dev set only), separately for single images (T = 1) and videos (T > 1).
"""
import math


def regime(T, calib=None):
    if T == 1:
        return "single"
    if T <= 3 and (calib is None or "short" in calib):  # stage 1b: 2-3 frames get their own thresholds
        return "short"
    return "video"


def decide(delta, sigma, T, calib):
    th = calib[regime(T, calib)]
    return abs(delta) > th["kappa"] * sigma and sigma < th["sigma_max"]


def apply(f0, delta, sigma, T, calib):
    """Returns (focal, adopted). Not adopted -> f0 unchanged (same Python float, no arithmetic)."""
    if decide(delta, sigma, T, calib):
        return f0 * math.exp(delta), True
    return f0, False
