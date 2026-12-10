"""Consensus Scale (CS): one image-wide factor for the Depth Pro 2-H+ prediction.

Two cues are read from other frozen models; neither cue uses ground truth.
  * focal cue  s_f = f_S / f_H   (MA-Student focal length over DP2-H+ focal length)
  * depth cue  s_d = exp(median(log D_M - log D_H)) on smooth, jointly valid pixels (MoGe-2)

The cues are combined by a reliability-weighted log-mean with a pseudo-weight on
"no correction", so the factor always shrinks toward 1. If no cue is reliable, or
the two cues disagree by more than exp(0.5) ~ 1.65x, the factor falls back to 1.

The arithmetic follows the frozen release (legacy file ``fusion.py``) exactly, so the
outputs are bitwise identical to the evaluated predictions.
"""
import math

import numpy as np

# Frozen thresholds (also stored in frozen/frozen_config.json under "fusion").
DEFAULT = dict(
    coverage=.25,      # minimum fraction of pixels usable for the depth cue
    mad=.25,           # maximum median absolute deviation of the log ratio
    grid_mad=.30,      # maximum spread of the 4x4 cell medians around the global median
    min_scale=.5,      # cues outside [min_scale, max_scale] are ignored
    max_scale=2.,
    conflict=.50,      # |log(s_f / s_d)| above this means the cues disagree -> fallback
    focal_weight=.5,   # weight of the focal cue
    depth_weight=.5,   # base weight of the depth cue (scaled by its reliability)
    anchor=.35,        # pseudo-weight on log(1) = 0, i.e. "keep the original scale"
)

EDGE_LOG_STEP = .20    # neighbours differing by more than this in log depth count as an edge


def _smooth_pixels(depth):
    """Pixels whose log depth differs by at most EDGE_LOG_STEP from all four neighbours."""
    with np.errstate(invalid='ignore', divide='ignore'):
        log = np.log(depth)
        ok = np.ones(depth.shape, bool)
        ok[1:, :] &= (abs(np.diff(log, axis=0)) <= EDGE_LOG_STEP)
        ok[:, 1:] &= (abs(np.diff(log, axis=1)) <= EDGE_LOG_STEP)
        ok[:-1, :] &= (abs(np.diff(log, axis=0)) <= EDGE_LOG_STEP)
        ok[:, :-1] &= (abs(np.diff(log, axis=1)) <= EDGE_LOG_STEP)
    return ok


def depth_cue(main, auxiliary, aux_valid=None):
    """Robust depth ratio auxiliary / main and its reliability statistics.

    Returns None if no pixel is usable, otherwise a dict with
    ``scale`` (s_d), ``coverage`` (c), ``mad`` (m) and ``grid_mad`` (g).
    """
    a, b = np.asarray(main), np.asarray(auxiliary)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('expected equal HxW depth arrays')
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if aux_valid is not None:
        aux_valid = np.asarray(aux_valid, dtype=bool)
        if aux_valid.shape != a.shape:
            raise ValueError('bad auxiliary mask')
        ok &= aux_valid
    ok &= _smooth_pixels(a) & _smooth_pixels(b)
    if not ok.any():
        return None

    delta = np.zeros(a.shape, dtype=np.float64)
    delta[ok] = np.log(b[ok].astype('float64')) - np.log(a[ok].astype('float64'))
    center = float(np.median(delta[ok]))

    # Medians of a 4x4 grid of cells: an image-wide scale error makes them agree.
    medians = []
    for rows in np.array_split(np.arange(a.shape[0]), 4):
        for cols in np.array_split(np.arange(a.shape[1]), 4):
            cell = np.ix_(rows, cols)
            valid = ok[cell]
            if valid.sum() >= max(4, valid.size * .15):
                medians.append(float(np.median(delta[cell][valid])))

    return dict(
        scale=math.exp(center),
        coverage=float(ok.mean()),
        mad=float(np.median(abs(delta[ok] - center))),
        grid_mad=float(np.median(abs(np.array(medians) - center))) if len(medians) >= 4 else math.inf,
    )


def focal_cue(main_focal_px, auxiliary_focal_px):
    """Focal ratio f_aux / f_main, or None if either focal length is invalid."""
    if not all(math.isfinite(v) and v > 0 for v in (main_focal_px, auxiliary_focal_px)):
        return None
    return auxiliary_focal_px / main_focal_px


def scale_variants(focal, depth, cfg=None):
    """Compute the factor of every scale variant from the two cues.

    Returns ``(variants, reason)``. ``variants['coscale_s']`` is the frozen Consensus
    Scale factor; the other keys are the ablation variants reported in the paper.
    ``reason`` is '' when a correction is applied, otherwise why the factor fell back to 1.
    """
    c = dict(DEFAULT, **(cfg or {}))

    def valid(x):
        return x is not None and math.isfinite(x) and x > 0

    d = depth['scale'] if depth else None
    out = {}
    if valid(focal):
        out['cue_focal'] = float(focal)
    if valid(d):
        out['cue_depth'] = float(d)

    # Fixed ablation controls; a missing cue counts as 1.
    f1 = focal if valid(focal) else 1.
    d1 = d if valid(d) else 1.
    out['fuse_mean'] = (f1 + d1) / 2
    out['fuse_fixed'] = math.exp(.65 * math.log(f1) + .35 * math.log(d1))

    # Reliability-weighted log-mean with shrinkage toward 1.
    def in_bounds(x):
        return valid(x) and c['min_scale'] <= x <= c['max_scale']

    eligible = []
    if in_bounds(focal):
        eligible.append((focal, c['focal_weight']))
    if (in_bounds(d) and depth['coverage'] >= c['coverage'] and depth['mad'] <= c['mad']
            and depth['grid_mad'] <= c['grid_mad']):
        eligible.append((d, c['depth_weight'] * depth['coverage'] / (1 + depth['mad'] + depth['grid_mad'])))
    total = sum(w for _, w in eligible)
    out['coscale_s_no_fallback'] = math.exp(sum(w * math.log(s) for s, w in eligible) / (c['anchor'] + total))

    if not eligible:
        reason = 'no_reliable_candidate'
    elif len(eligible) == 2 and abs(math.log(eligible[0][0] / eligible[1][0])) > c['conflict']:
        reason = 'conflict'
    else:
        reason = ''
    out['coscale_s'] = 1. if reason else out['coscale_s_no_fallback']
    return out, reason
