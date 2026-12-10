"""Local repair (LR) of coherent per-pixel outliers, explored during development.

Not part of the frozen CoScale method. It is used by the secondary candidate
CoScale+LR (``coscale_lr``) and by the development variants Fill-Only and LR.
A pixel of the main map is repaired only when MA-Student and MoGe-2 agree with each
other and a neighbourhood of pixels disagrees with the main map in the same direction.
All functions are pure: no file access, no dataset identifiers, no ground truth.
"""
from dataclasses import dataclass

import numpy as np


def mean5(mask):
    """Fraction of True pixels in each 5x5 window (edge padding), via a summed-area table."""
    pad = np.pad(mask, 2, mode='edge').astype(np.int32)
    ps = np.pad(pad, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    return (ps[5:, 5:] - ps[:-5, 5:] - ps[5:, :-5] + ps[:-5, :-5]) / 25.


@dataclass(frozen=True)
class RepairProfile:
    aux_tol: float = .30            # |log(D_S / D_M)| below this: the two auxiliary models agree
    discrepancy: float = .70        # |log(main / aux)| above this: the main pixel is an outlier
    support: float = .60            # required fraction of outliers in the 5x5 neighbourhood
    mix: float = .75                # log-space blend weight given to the auxiliary depth
    ratio_min_overlap: float = .20  # minimum overlap to estimate an auxiliary-to-main ratio
    ratio_max_mad: float = .30      # maximum log-ratio spread for that estimate


def valid(d, mask=None):
    good = np.isfinite(d) & (d > 0)
    return good if mask is None else good & mask


def log_safe(d, ok):
    """log(d) where ok, 0 elsewhere (avoids warnings on invalid pixels)."""
    return np.log(np.where(ok, d, 1.))


def agree(a, b, ao, bo, tol):
    """Pixels where two valid maps agree within ``tol`` in log depth."""
    return ao & bo & (np.abs(log_safe(a, ao) - log_safe(b, bo)) <= tol)


def ratio(main, aux, ok, p):
    """Robust multiplicative auxiliary-to-main scale on the overlap, or None if unreliable."""
    if np.count_nonzero(ok) < max(4, int(ok.size * p.ratio_min_overlap)):
        return None
    q = np.log(main[ok]) - np.log(aux[ok])
    center = np.median(q)
    if np.median(np.abs(q - center)) > p.ratio_max_mad:
        return None
    scale = float(np.exp(center))
    return scale if .50 <= scale <= 2. else None


def repair_regions(main, good, student, sv, moge, mv, p, aligned):
    """Auxiliary depth, auxiliary-agreement mask and coherent outlier mask.

    Returns (aux, both_agree, coherent_outliers, success). With ``aligned`` the two
    auxiliary maps are first rescaled to the main map; this can fail (success=False).
    """
    sa, ma = student, moge
    both = agree(student, moge, sv, mv, p.aux_tol)
    if aligned:
        s = ratio(main, student, good & both, p)
        m = ratio(main, moge, good & both, p)
        if s is None or m is None:
            return student, np.zeros_like(both), np.zeros_like(both), False
        sa, ma = student * s, moge * m
        both = agree(sa, ma, sv, mv, p.aux_tol)
    sl, ml = log_safe(sa, sv), log_safe(ma, mv)
    aux = np.exp((sl + ml) * .5)
    d = log_safe(main, good) - log_safe(aux, both)
    positive = good & both & (d > p.discrepancy)
    negative = good & both & (d < -p.discrepancy)
    # Keep coherent anomalies only, not isolated depth-edge differences.
    coherent = (positive & (mean5(positive) >= p.support)
                | negative & (mean5(negative) >= p.support))
    return aux, both, coherent, True


def fill_only(main, good, student, sv, moge, mv, p, mode):
    """Fill-Only: fill invalid main pixels from MA-Student without changing valid pixels.

    mode 'direct' fills wherever Student is valid, 'strict' only where Student and MoGe
    agree, 'aligned' additionally rescales Student to the main map first.
    """
    if mode == 'direct':
        return np.where(~good & sv, student, main), ''
    both = agree(student, moge, sv, mv, p.aux_tol)
    if mode == 'strict':
        return np.where(~good & both, student, main), ''
    scale = ratio(main, student, good & both, p)
    if scale is None:
        return main.copy(), 'overlap_unreliable'
    return np.where(~good & both, student * scale, main), ''


def local_repair(main, good, student, sv, moge, mv, p, *, aligned=False):
    """Fill holes where the auxiliaries agree and blend coherent outliers toward them."""
    aux, both, coherent, success = repair_regions(main, good, student, sv, moge, mv, p, aligned)
    if not success:
        return main.copy(), 'overlap_unreliable'
    out = main.copy()
    out[~good & both] = aux[~good & both]
    # Index only finite contributors, so 0 * inf is never evaluated.
    out[coherent] = np.exp((1 - p.mix) * np.log(main[coherent]) + p.mix * np.log(aux[coherent]))
    return out, ''


def development_variants(h, m, s, hv, mv, sv, base, p):
    """Yield (name, prediction, reference, reason) for the CPU development variants.

    ``base`` is the CoScale-S map (scaled DP2-H+). Names match the report's supplement.
    """
    hv, mv, sv = valid(h, hv), valid(m, mv), valid(s, sv)
    bv = valid(base, hv)
    switch = np.count_nonzero(~sv) < np.count_nonzero(~bv)
    yield ('coscale_sv', s.copy() if switch else base.copy(), base,
           'student_fewer_invalid' if switch else 'keep_coscale_s')
    outputs = {}
    for mode in ('direct', 'strict', 'aligned'):
        tup = fill_only(base, bv, s, sv, m, mv, p, mode)
        outputs[mode] = tup
        yield 'fill_only_' + mode, tup[0], base, tup[1]
    # Leave every valid CoScale-S pixel unchanged unless both model and local checks pass.
    aux, both, coherent, _ = repair_regions(base, bv, s, sv, m, mv, p, False)
    d = outputs['direct'][0].copy()
    d[coherent] = aux[coherent]
    yield 'lr_finite', d, base, ''
    d, why = local_repair(h, hv, s, sv, m, mv, p)
    yield 'lr_only', d, h, why
    d, why = local_repair(base, bv, s, sv, m, mv, p)
    yield 'cs_lr', d, base, why
    d, why = local_repair(base, bv, s, sv, m, mv, p, aligned=True)
    yield 'cs_lr_aligned', d, base, why
    # Complementary control: keep Student wherever it is valid, fill from DP2-H+ only.
    yield 'student_fill', np.where(~sv & hv, h, s), s, ''
