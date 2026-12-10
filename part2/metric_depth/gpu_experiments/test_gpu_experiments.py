import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import tempfile
import numpy as np
from gpu_experiments import parse_level,diagnostics,aggregate,run,write

class GPUPipelineTests(unittest.TestCase):
    def test_default_and_levels(self):
        self.assertIsNone(parse_level('default'));self.assertEqual(parse_level('0'),0);self.assertEqual(parse_level('9'),9)
        for value in ['-1','10','None','invalid']:
            with self.assertRaises(ValueError):parse_level(value)

    def test_signed_ratio_uses_unclipped_prediction(self):
        gt=np.full((480,640),5,np.float32);pred=np.full(gt.shape,15,np.float32)
        d=diagnostics(pred,gt)
        self.assertEqual(d['median_raw_pred_gt_ratio'],3)
        self.assertAlmostEqual(d['image_gt_over_raw_pred_median'],1/3)
        self.assertEqual(d['raw_over_10m_pixels'],426*560)

    def test_boundary_band_is_in_evaluation_mask(self):
        gt=np.full((480,640),2,np.float32);gt[:,320:]=4
        d=diagnostics(gt.copy(),gt)
        self.assertGreater(d['boundary_band_fraction'],0)
        self.assertEqual(d['boundary_band_absrel'],0)
        self.assertEqual(d['non_boundary_absrel'],0)

    def test_aggregation_does_not_select_from_test(self):
        rows=[]
        for i,score in [(1,.1),(2,.5)]:
            rows.append({'matlab_id':i,'absrel':score,'rmse_m':score,'delta1':1-score,'inference_ms':1.,'median_raw_pred_gt_ratio':1.,'boundary_band_absrel':score,
                'non_boundary_absrel':score,'encoder_h':434,'encoder_w':574,'gpu_peak_allocated_mib':None,'gpu_peak_reserved_mib':None,'fx_px':518.})
        result=aggregate(rows,{2})
        self.assertAlmostEqual(result['all']['absrel'],.3)
        self.assertEqual(result['validation']['absrel'],.5)
        self.assertIsNone(result['peak_gpu_allocated_mib'])

    def test_completed_resume_does_not_rewrite_frozen_parent_metadata(self):
        with tempfile.TemporaryDirectory() as name:
            out=Path(name);signature={'fixture':1}
            write(out/'run.json',{'signature':signature,'status':'complete'})
            write(out/'samples/0001.json',{'matlab_id':1,'zero_based_index':0})
            write(out/'summary.json',{'status':'complete','images_evaluated':1})
            before=(out/'run.json').read_bytes();args=SimpleNamespace(data=out)
            with patch('gpu_experiments.input_signature',return_value=signature),patch('gpu_experiments.load_splits',return_value={'train':np.array([0])}),patch('gpu_experiments.Model') as model:
                result=run(args,'default','train',out,False)
                model.assert_not_called()
            self.assertEqual(result['status'],'complete');self.assertEqual((out/'run.json').read_bytes(),before)

if __name__=='__main__':unittest.main(verbosity=2)
