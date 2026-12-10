"""CoScale: Consensus Scale + validity selection + hole filling on three cached predictions.

Input per image: the predictions of three frozen models on the same RGB image
(DP2-H+ depth and focal length, MoGe-2-L depth, MA-Student depth and focal length).
Output: one camera-axis depth map in meters at the original resolution.

Usage
  python -m coscale.pipeline selftest
  python -m coscale.pipeline cache --rgb img.png --hplus h.npz --moge m.npz --student s.npz --out out.npz
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import consensus_scale as cs
from .invalid_pixels import select_and_fill, valid

MODELS = ('hplus', 'moge', 'student')          # cache order: DP2-H+, MoGe-2-L, MA-Student
FROZEN = Path(__file__).resolve().parent.parent / 'frozen'
FROZEN_CONFIG = FROZEN / 'frozen_config.json'


def load_lock(path=FROZEN_CONFIG):
    """Frozen model hashes and fusion thresholds (configuration ``E12d-v1``)."""
    return json.loads(Path(path).read_text())


def fuse(hplus, moge, student, cfg):
    """Run CoScale on one image.

    Each model argument is a tuple (depth, mask, focal_px); MoGe's focal length is unused.
    Returns (depth, valid_mask, scaled_hplus, diagnostics).
    """
    h, hm, hf = hplus
    m, mm, _ = moge
    s, sm, sf = student
    h, m, s = (np.asarray(x, dtype=np.float64) for x in (h, m, s))
    if h.ndim != 2 or any(x.shape != h.shape for x in (m, s, hm, mm, sm)):
        raise ValueError('Model depth and mask shapes must match the original image')
    hv, mv, sv = (valid(z, q) for z, q in ((h, hm), (m, mm), (s, sm)))

    # 1) Consensus Scale on DP2-H+.
    factors, why = cs.scale_variants(cs.focal_cue(hf, sf), cs.depth_cue(h, m, mv), cfg)
    scale = factors['coscale_s']
    scaled = h * scale

    # 2) Validity selection and hole filling.
    depth, mask, filled, use_student, scaled_valid = select_and_fill(h, hv, s, sv, scaled)
    diag = dict(branch='student' if use_student else 'scaled_hplus',
                scale=scale, scale_fallback=why, filled=int(filled.sum()),
                hplus_raw_invalid=int((~hv).sum()), scaled_hplus_invalid=int((~scaled_valid).sum()),
                student_invalid=int((~sv).sum()), output_invalid=int((~mask).sum()))
    return depth, mask, scaled, diag


def file_sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cache_inputs(rgb, paths, lock):
    """Load the three model caches for one RGB image and check they belong to it.

    Each cache must match the RGB SHA-256, the image size and the frozen model configuration.
    """
    digest = file_sha(rgb)
    with Image.open(rgb) as im:
        shape = im.size[::-1]
    result = []
    for model, path in zip(MODELS, paths, strict=True):
        with np.load(path, allow_pickle=False) as x:
            d, q, f = x['depth'], x['mask'], float(x['focal_px'])
            if (d.shape != shape or q.shape != shape or str(x['rgb_sha256']) != digest
                    or str(x['config_sha256']) != lock['models'][model]['config_sha256']
                    or not np.isfinite(f) or f <= 0):
                raise ValueError(f'Incompatible cache: {model} {path}')
            result.append((d, q, f))
    return result


def selftest(cfg):
    """Known-answer checks for selection, filling, invalid numerics and fallback."""
    z = np.array([[2., np.inf], [np.nan, -1.]])
    s = np.array([[7., 3.], [0., 4.]])
    q = np.ones(z.shape, dtype=bool)
    out, mask, fill, sw, _ = select_and_fill(z, valid(z, q), s, valid(s, q), z)
    assert sw and np.array_equal(out, s) and mask.sum() == 3 and not fill.any()
    z[1, 1] = 2.
    s[0, 0] = 0.
    out, mask, fill, sw, _ = select_and_fill(z, valid(z, q), s, valid(s, q), z)
    assert not sw and fill.sum() == 1 and out[0, 1] == 3. and np.isnan(out[1, 0])
    z = np.array([[2., 4.], [6., 8.]])
    out, mask, base, diag = fuse((z, q, 100.), (z, np.zeros_like(q), 100.), (z, q, 500.), cfg)
    assert np.array_equal(out, z) and np.array_equal(base, z) and mask.all()
    assert diag['scale_fallback'] == 'no_reliable_candidate' and diag['branch'] == 'scaled_hplus'
    z = np.array([[np.inf, 4.], [6., 8.]])
    s = np.array([[3., 0.], [6., 8.]])
    out, mask, fill, sw, _ = select_and_fill(z, valid(z, q), s, valid(s, q), z)
    assert not sw and fill.sum() == 1 and out[0, 0] == 3. and mask.all()
    print('PASS CoScale: strict tie, single-side fill, both-invalid, invalid numerics, scale fallback')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('selftest', 'cache'))
    p.add_argument('--lock', type=Path, default=FROZEN_CONFIG)
    for key in ('rgb', *MODELS, 'out'):
        p.add_argument('--' + key, type=Path)
    a = p.parse_args()
    lock = load_lock(a.lock)
    if a.mode == 'selftest':
        selftest(lock['fusion'])
        return
    if not all((a.rgb, a.hplus, a.moge, a.student, a.out)):
        p.error('cache mode requires RGB, all three caches and an output .npz')
    if a.out.suffix != '.npz' or a.out.exists():
        p.error('output must be a new .npz path')
    vals = cache_inputs(a.rgb, [a.hplus, a.moge, a.student], lock)
    depth, mask, _, diag = fuse(*vals, lock['fusion'])
    with a.out.open('xb') as f:
        np.savez_compressed(f, depth=depth, mask=mask, diagnostics_json=json.dumps(diag, sort_keys=True))


if __name__ == '__main__':
    main()
