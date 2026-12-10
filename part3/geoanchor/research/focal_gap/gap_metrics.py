"""Metrics for the focal-gap experiment: metric depth, NO scale alignment, per frame then averaged.

Also reports how the per-frame metric scale wanders over time (needs GT depth, no pose):
s_t = median(pred_t / gt_t) over valid pixels. A clip with consistent metric scale has constant s_t.
"""
import numpy as np


def frame_metrics(pred, gt, dmin=0.1, dmax=10.0):
    v = (gt > dmin) & (gt < dmax) & np.isfinite(pred) & (pred > 0)
    if v.sum() < 500:
        return None
    p, g = np.clip(pred[v], dmin, dmax), gt[v]
    r = np.maximum(p / g, g / p)
    return {"abs_rel": float(np.mean(np.abs(p - g) / g)),
            "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
            "delta1": float(np.mean(r < 1.25)),
            "scale": float(np.median(pred[v] / g))}


def clip_metrics(preds, gts, fx_used, fx_gt, dmin=0.1, dmax=10.0):
    rows = [frame_metrics(p, g, dmin, dmax) for p, g in zip(preds, gts)]
    ok = [i for i, r in enumerate(rows) if r is not None]
    R = {k: np.array([rows[i][k] for i in ok]) for k in ["abs_rel", "rmse", "delta1", "scale"]}
    ls = np.log(R["scale"])
    f = np.asarray(fx_used, float)
    return {
        "frames": len(ok),
        "abs_rel": float(R["abs_rel"].mean()),
        "rmse": float(R["rmse"].mean()),
        "delta1": float(R["delta1"].mean()),
        # metric scale bias and its stability over time
        "scale_median": float(np.exp(np.median(ls))),
        "scale_log_std": float(ls.std()),
        "scale_adjacent_jump_pct": float(100 * np.mean(np.abs(np.diff(ls)))),
        # focal length actually used for each frame vs GT
        "fx_median": float(np.median(f)),
        "fx_err_median_pct": float(100 * np.median(np.abs(f / fx_gt - 1))),
        "fx_log_std": float(np.log(f).std()),
    }
