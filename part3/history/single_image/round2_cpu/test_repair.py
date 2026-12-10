import hashlib
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
from repair import Profile,predictions

class Check(unittest.TestCase):
    def setup_arrays(self):
        a=np.full((12,12),10.);return a.copy(),a.copy(),a.copy()
    def run_alg(self,h,m,s, base=None):
        f=lambda x:np.isfinite(x)&(x>0)
        return {k:(y,why) for k,y,_,why in predictions(h,m,s,f(h),f(m),f(s),h if base is None else base,Profile())}
    def test_all_valid_no_change(self):
        h,m,s=self.setup_arrays()
        for d,_ in self.run_alg(h,m,s).values(): np.testing.assert_array_equal(d,h)
    def test_inf_replaced_but_not_conflict(self):
        h,m,s=self.setup_arrays()
        h[0,:3]=[np.inf,np.nan,-1.];m[0,1]=1000.;s[0,2]=np.inf
        r=self.run_alg(h,m,s)
        self.assertEqual(r['E7_direct'][0][0,0],10.)
        self.assertEqual(r['E7_direct'][0][0,1],10.)
        self.assertTrue(np.isnan(r['E7_strict'][0][0,1]))
        self.assertEqual(r['E7_strict'][0][0,2],-1.)
        self.assertFalse(np.isnan(r['E9_local'][0][0,0]))
    def test_no_candidates_retains_inf(self):
        h,m,s=self.setup_arrays()
        h[:]=m[:]=s[:]=np.inf
        for d,_ in self.run_alg(h,m,s).values(): self.assertTrue(np.isposinf(d).all())
    def test_coherent_finite_anomaly(self):
        h,m,s=self.setup_arrays();h[2:9,2:9]=100.
        r=self.run_alg(h,m,s)
        self.assertEqual(r['E7_direct'][0][5,5],100.)
        self.assertAlmostEqual(r['E8_finite'][0][5,5],10.)
        self.assertGreater(r['E9_local'][0][5,5],10.)
        self.assertLess(r['E9_local'][0][5,5],100.)
        h[:]=10.;h[5,5]=100.
        self.assertEqual(self.run_alg(h,m,s)['E8_finite'][0][5,5],100.)
    def test_predictions_identical_with_truth_missing_or_replaced(self):
        h,m,s=self.setup_arrays();h[3,3]=np.inf
        fingerprint=lambda:hashlib.sha256(b''.join(a.tobytes() for a,_ in self.run_alg(h,m,s).values())).hexdigest()
        with tempfile.TemporaryDirectory() as t:
            scores=Path(t)/'truth.npy';scores.write_bytes(b'first mask')
            before=fingerprint()
            scores.unlink();self.assertEqual(before,fingerprint())
            scores.write_bytes(b'different mask')
            self.assertEqual(before,fingerprint())
if __name__=='__main__': unittest.main()
