"""Known-answer tests for scale estimation, raw-depth handling and fixed Demo."""
import unittest
import numpy as np
from calibrate import fit_image_scale,global_scale,apply_scale,background_blur


class CalibrationTests(unittest.TestCase):
    def test_known_uniform_scale_is_recovered(self):
        gt=np.full((480,640),2,np.float32)
        pred=np.full(gt.shape,4,np.float32)
        self.assertEqual(fit_image_scale(pred,gt),.5)
        np.testing.assert_array_equal(apply_scale(pred,.5),gt)

    def test_fit_uses_raw_depth_above_evaluation_cap(self):
        gt=np.full((480,640),5,np.float32)
        pred=np.full(gt.shape,15,np.float32)
        self.assertAlmostEqual(fit_image_scale(pred,gt),1/3)
        np.testing.assert_allclose(apply_scale(pred,1/3),5)

    def test_crop_and_gt_mask_exclude_invalid_values(self):
        gt=np.full((480,640),2,np.float32);pred=np.full(gt.shape,4,np.float32)
        gt[:45]=9;gt[471:]=9;gt[:,:41]=9;gt[:,601:]=9
        gt[50:70,50:70]=np.nan;gt[70:90,50:70]=10;gt[90:110,50:70]=.001
        self.assertEqual(fit_image_scale(pred,gt),.5)

    def test_median_is_robust_and_images_equal_weighted(self):
        self.assertEqual(global_scale([.5,1.,100.]),1.)
        gt=np.full((480,640),2,np.float32);pred=np.full(gt.shape,4,np.float32)
        pred[100:110,100:110]=.1
        self.assertEqual(fit_image_scale(pred,gt),.5)

    def test_invalid_scales_and_raw_predictions_fail(self):
        for scale in [0,-1,np.nan,np.inf]:
            with self.assertRaises(ValueError):global_scale([scale])
        with self.assertRaises(ValueError):fit_image_scale(np.zeros((480,640),np.float32),np.ones((480,640),np.float32))

    def test_application_occurs_before_metric_clipping(self):
        pred=np.full((480,640),15,np.float32)
        np.testing.assert_allclose(apply_scale(pred,.5),7.5)
        self.assertNotEqual(float(apply_scale(pred,.5)[0,0]),float(np.clip(pred,.001,10)[0,0]*.5))

    def test_identity_preserves_depth_and_does_not_modify_source(self):
        pred=np.full((480,640),2,np.float32);old=pred.copy()
        np.testing.assert_array_equal(apply_scale(pred,1),old)
        apply_scale(pred,.8);np.testing.assert_array_equal(pred,old)

    def test_fixed_metric_demo_changes_with_scale_not_normalization(self):
        rgb=np.zeros((32,32,3),np.uint8);rgb[::2,::2]=255
        settings={'focus_limit_m':2.,'transition_m':1.,'gaussian_sigma_px':12.}
        original,alpha0=background_blur(rgb,np.full((32,32),3,np.float32),settings)
        calibrated,alpha1=background_blur(rgb,np.full((32,32),1.5,np.float32),settings)
        np.testing.assert_array_equal(alpha0,1);np.testing.assert_array_equal(alpha1,0)
        np.testing.assert_array_equal(calibrated,rgb)
        self.assertFalse(np.array_equal(original,calibrated))


if __name__=='__main__':unittest.main(verbosity=2)
