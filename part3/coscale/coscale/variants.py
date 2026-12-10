"""The nine compared methods of the paper, computed from the same three cached predictions.

Names follow the report (left) and map to the legacy keys of the archived result files
(right) through ``LEGACY_NAMES``:

  dp2_hplus     DP2-H+            (E0_H+)
  moge2         MoGe-2-L          (E0_MoGe)
  ma_student    MA-Student        (E0_Student_PointMap)
  coscale_s     CoScale-S (CS)    (E5_adaptive)
  coscale_sv    CoScale-SV (CS+VS)(E6_select)
  coscale_hf1   CoScale-HF1       (E12e)  fill only in the Student branch
  coscale       CoScale (frozen)  (E12d)
  student_fill  Student+Fill      (X_student_primary)
  coscale_lr    CoScale+LR        (E12c_fixed)
"""
import numpy as np

from . import local_repair
from .invalid_pixels import valid
from .pipeline import fuse

METHODS = ('dp2_hplus', 'moge2', 'ma_student', 'coscale_s', 'coscale_sv',
           'coscale_hf1', 'coscale', 'student_fill', 'coscale_lr')

LEGACY_NAMES = {
    'dp2_hplus': 'E0_H+', 'moge2': 'E0_MoGe', 'ma_student': 'E0_Student_PointMap',
    'cue_focal': 'E3_focal', 'cue_depth': 'E4_depth',
    'fuse_mean': 'E5_simple_mean', 'fuse_fixed': 'E5_fixed_weight',
    'coscale_s_no_fallback': 'E5_adaptive_no_conflict_fallback',
    'coscale_s': 'E5_adaptive', 'coscale_sv': 'E6_select', 'coscale_hf1': 'E12e',
    'coscale': 'E12d', 'student_fill': 'X_student_primary', 'coscale_lr': 'E12c_fixed',
    'fill_only_direct': 'E7_direct', 'fill_only_strict': 'E7_strict', 'fill_only_aligned': 'E7_aligned',
    'lr_finite': 'E8_finite', 'lr_only': 'E9_local', 'cs_lr': 'E10_full', 'cs_lr_aligned': 'X_aligned_local',
}
FROM_LEGACY = {v: k for k, v in LEGACY_NAMES.items()}


def predictions(vals, cfg):
    """All nine predictions for one image plus the CoScale diagnostics.

    ``vals`` is the output of ``pipeline.cache_inputs``: [(depth, mask, focal)] x 3.
    """
    (h, hq, _), (m, mq, _), (s, sq, _) = vals
    h, m, s = (x.astype('float64') for x in (h, m, s))
    hv, mv, sv = (valid(x, q) for x, q in ((h, hq), (m, mq), (s, sq)))
    z, _, b, diag = fuse(*vals, cfg)
    bv = valid(b, hv)
    use_s = diag['branch'] == 'student'
    student_fill = np.where(~sv & hv, h, s)

    # CoScale+LR: CoScale-S map with fixed-parameter local repair in the DP2-H+ branch.
    p = local_repair.RepairProfile()
    aux, both, coherent, _ = local_repair.repair_regions(b, bv, s, sv, m, mv, p, False)
    repaired = b.copy()
    repaired[~bv & both] = aux[~bv & both]
    repaired[coherent] = np.exp((1 - p.mix) * np.log(b[coherent]) + p.mix * np.log(aux[coherent]))

    out = (h, m, s, b,
           s if use_s else b,                      # coscale_sv
           student_fill if use_s else b,           # coscale_hf1
           z,                                      # coscale
           student_fill,                           # student_fill
           student_fill if use_s else repaired)    # coscale_lr
    return dict(zip(METHODS, out)), diag
