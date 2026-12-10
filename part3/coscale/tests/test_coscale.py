"""CPU tests for CoScale: frozen behaviour, selftest and an end-to-end seal -> score run.

Run from part3/coscale:  python -m unittest discover -s tests -v
"""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coscale import pipeline, variants  # noqa: E402


def synthetic_case(seed):
    """Same synthetic inputs as used to record tests/golden_synthetic.json."""
    rng = np.random.default_rng(seed)
    H, W = 48, 64
    yy, xx = np.mgrid[0:H, 0:W]
    base = 1 + 4 * yy / H + 0.5 * np.sin(xx / 7)
    h = base * (1 + .01 * rng.standard_normal((H, W)))
    m = base * [0.8, 0.8, 0.7, 1.3][seed % 4] * (1 + .01 * rng.standard_normal((H, W)))
    s = base * [0.85, 0.9, 1.9, 1.2][seed % 4] * (1 + .01 * rng.standard_normal((H, W)))
    h[rng.random((H, W)) < [0.02, 0.0, 0.05, 0.3][seed % 4]] = np.inf
    s[rng.random((H, W)) < [0.0, 0.01, 0.0, 0.05][seed % 4]] = np.nan
    q = np.ones((H, W), bool)
    fs = [525.0, 500.0, 900.0, 550.0][seed % 4]
    return [(h, q, 500.0), (m, q, 0.0), (s, q, fs)]


def array_sha(a):
    return hashlib.sha256(np.asarray(a, dtype='<f8', order='C').tobytes()).hexdigest()


class FrozenBehaviour(unittest.TestCase):
    def test_matches_legacy_release(self):
        """All nine methods reproduce the legacy release bit for bit."""
        golden = json.loads((ROOT / 'tests/golden_synthetic.json').read_text())['cases']
        cfg = pipeline.load_lock()['fusion']
        for seed, expected in golden.items():
            preds, diag = variants.predictions(synthetic_case(int(seed)), cfg)
            self.assertEqual(list(preds), list(variants.METHODS))
            self.assertEqual({k: array_sha(v) for k, v in preds.items()}, expected['hashes'], seed)
            self.assertEqual(diag, expected['diag'], seed)

    def test_selftest(self):
        pipeline.selftest(pipeline.load_lock()['fusion'])

    def test_frozen_runner_hash(self):
        """frozen/run_gpu.py must stay byte-identical: its hash is part of every cache key."""
        lock = pipeline.load_lock()
        self.assertEqual(pipeline.file_sha(ROOT / 'frozen/run_gpu.py'),
                         lock['models']['hplus']['config']['implementation'])


class EndToEnd(unittest.TestCase):
    def test_seal_then_score_nyu(self):
        lock = pipeline.load_lock()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            rgb = t / 'img.png'
            Image.fromarray(np.zeros((480, 640, 3), np.uint8)).save(rgb)
            digest = pipeline.file_sha(rgb)
            yy = np.mgrid[0:480, 0:640][0]
            truth = 1.0 + 4.0 * yy / 480
            for model, factor, focal in (('hplus', 1.2, 600.), ('moge', 1.0, 520.), ('student', 1.0, 500.)):
                np.savez(t / f'{model}.npz', depth=truth * factor, mask=np.ones((480, 640), bool), focal_px=focal,
                         rgb_sha256=digest, config_sha256=lock['models'][model]['config_sha256'])
            (t / 'inputs.csv').write_text('image_id,rgb,hplus,moge,student\nimg,img.png,hplus.npz,moge.npz,student.npz\n')
            np.save(t / 'truth.npy', truth)
            (t / 'truth.csv').write_text('image_id,sequence,family,dataset,truth\nimg,img,img,nyu,truth.npy\n')
            run = lambda *a: subprocess.run([sys.executable, *map(str, a)], check=True, capture_output=True)
            run(ROOT / 'scripts/seal_variants.py', '--inputs', t / 'inputs.csv', '--out', t / 'sealed')
            run(ROOT / 'scripts/score.py', '--manifest', t / 'truth.csv', '--predictions', t / 'sealed/sealed.csv',
                '--out', t / 'scored')
            with (t / 'scored/summary.csv').open() as f:
                rows = {r['method']: r for r in csv.DictReader(f)}
            self.assertEqual(set(rows), set(variants.METHODS))
            # DP2-H+ is 20% too far because its focal length is 20% too long; both cues point to 1/1.2.
            self.assertGreater(float(rows['dp2_hplus']['absrel']), float(rows['coscale']['absrel']))


if __name__ == '__main__':
    unittest.main()
