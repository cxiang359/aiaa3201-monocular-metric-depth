import unittest
import numpy as np
from round2 import weighted_median,scene_partition,guided_refinement,transform,edge_scores


class Round2Tests(unittest.TestCase):
    def test_weighted_median_minimizes_known_absrel_objective(self):
        pred=np.array([1.,2.]);gt=np.ones(2);weights=np.full(2,.5)
        s=weighted_median(gt/pred,weights*pred/gt)
        self.assertEqual(s,.5)
        objective=lambda a:np.sum(weights*np.abs(a*pred-gt)/gt)
        self.assertLessEqual(objective(s),min(objective(x) for x in np.linspace(.1,1.5,100)))

    def test_invalid_weighted_data_fails(self):
        for weights in [[0,1],[-1,1],[np.nan,1]]:
            with self.assertRaises(ValueError):weighted_median([1,2],weights)

    def test_scene_split_is_deterministic_and_disjoint(self):
        scene={1:'a',2:'a',3:'b',4:'c',5:'d',6:'e',7:'f'}
        a,b,names=scene_partition(scene,'fixed',.2)
        self.assertEqual((a,b,names),scene_partition(scene,'fixed',.2))
        self.assertFalse(set(a)&set(b));self.assertEqual(set(a)|set(b),set(scene))
        self.assertFalse({scene[i] for i in a}&{scene[i] for i in b})

    def test_identity_and_affine_do_not_clip_at_ten_before_scoring(self):
        p=np.full((32,32),12,np.float32);rgb=np.zeros((32,32,3),np.uint8);none={'name':'none'}
        np.testing.assert_array_equal(transform(p,rgb,{'a':1,'b':0},none),p)
        np.testing.assert_allclose(transform(p,rgb,{'a':.5,'b':.2},none),6.2)

    def test_guided_filter_preserves_constant_depth(self):
        rgb=np.random.default_rng(0).integers(0,256,(32,32,3),dtype=np.uint8)
        p=np.full((32,32),3,np.float32);old=p.copy()
        q=guided_refinement(p,rgb,{'name':'guided','radius':4,'epsilon':.001,'blend':.5})
        np.testing.assert_allclose(q,3,atol=2e-5);np.testing.assert_array_equal(p,old)

    def test_depth_discontinuity_metric_known_match_and_mismatch(self):
        gt=np.ones((480,640),np.float32);gt[:,320:]=3
        self.assertEqual(edge_scores(gt,gt)['edge_f1'],1.)
        self.assertEqual(edge_scores(np.ones_like(gt),gt)['edge_f1'],0.)


if __name__=='__main__':unittest.main(verbosity=2)
