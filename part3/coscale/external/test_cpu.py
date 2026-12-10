"""CPU unit tests for the external-dataset scoring helpers."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageChops

import inventory
import paired_lists
import score_external as score
import stage_rgb


class CPU(unittest.TestCase):
    def test_metrics(self):
        gt = np.array([[2., 4., 10., np.inf, 100.]])
        pred = np.array([[2.5, np.nan, np.inf, 0., 2.]])
        mask = np.array([[1, 1, 1, 1, 0]])
        r = score.metrics(gt, pred, mask, 80., 1)
        self.assertEqual(r["pixels"], 3)
        self.assertEqual(r["delta1"], 0.)  # exactly 1.25 is not a hit
        self.assertAlmostEqual(r["absrel"], (.25 + 3.999/4 + 7)/3)
        arr = np.arange(12, dtype=">f4").reshape(3, 4).T
        self.assertEqual(score.array_sha(arr), hashlib.sha256(np.asarray(arr, dtype="<f8", order="C").tobytes()).hexdigest())

    def test_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            values = np.array([[0, 256, 65535]], dtype=np.uint16)
            Image.fromarray(values).save(p/"k.png")
            dep, mask = score.truth("kitti", p/"k.png", (1, 3))
            np.testing.assert_equal(dep, values/256.)
            self.assertIsNone(mask)
            np.array([[1., np.inf, 3.]], dtype="<f4").tofile(p/"eth.jpg")
            dep, _ = score.truth("eth3d", p/"eth.jpg", (1, 3))
            np.testing.assert_equal(dep, [[1., np.inf, 3.]])
            with self.assertRaises(ValueError):
                score.truth("eth3d", p/"eth.jpg", (2, 2))
            np.save(p/"d.npy", np.ones((1, 3, 1), dtype=np.float32))
            np.save(p/"m.npy", np.array([[1, 0, 1]], dtype=bool))
            with self.assertRaisesRegex(ValueError, "geometry"):
                score.truth("diode", p/"d.npy", (1, 3), p/"m.npy")
            dep, mask = score.truth("diode", p/"d.npy", (1, 3), p/"m.npy", diode_geometry="axial")
            np.testing.assert_equal(dep, [[1, 1, 1]])
            np.testing.assert_equal(mask, [[1, 0, 1]])
            # Release file mappings before TemporaryDirectory cleanup on Windows.
            del dep, mask

    def test_orientation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            image = Image.fromarray(np.arange(36, dtype=np.uint8).reshape((3, 4, 3)))
            exif = image.getexif()
            exif[274] = 6
            image.save(p/"source.JPG", exif=exif)
            dest = p/"output.png"
            dest.write_bytes(b"truncated")
            result = stage_rgb.stage(p/"source.JPG", dest)
            self.assertEqual(result, stage_rgb.stage(p/"source.JPG", dest))
            with Image.open(dest) as out, Image.open(p/"source.JPG") as src:
                self.assertEqual(out.size, (4, 3))
                self.assertFalse(out.getexif())
                self.assertIsNone(ImageChops.difference(src, out).getbbox())
            image.save(p/"original.png", compress_level=1)
            stage_rgb.stage(p/"original.png", dest)
            self.assertEqual(dest.read_bytes(), (p/"original.png").read_bytes())

    def test_kitti_boundaries_and_groups(self):
        values = np.array([[0., 1., 256., 20480., 20481.]])/256
        self.assertEqual(score.metrics(values, values, None, 80.)["pixels"], 3)
        ids = ["2011_09_26_drive_0002_sync_groundtruth_depth_0000000005_image_02.png",
               "2011_09_26_drive_0002_sync_groundtruth_depth_0000000005_image_03.png"]
        self.assertNotEqual(*ids)
        groups = [paired_lists.KITTI_ID.fullmatch(i)[1] for i in ids]
        self.assertEqual(*groups)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"000001.npz"
            self.assertEqual(inventory.check(p,"a","b",(1,2)), "missing")
            p.write_bytes(b"bad")
            self.assertEqual(inventory.check(p,"a","b",(1,2)), "unreadable")
            np.savez(p, depth=np.ones((1,2)), mask=np.ones((1,2), bool), focal_px=2.,
                     rgb_sha256="a", config_sha256="b")
            self.assertEqual(inventory.check(p,"a","b",(1,2)), "hit")
            self.assertEqual(inventory.check(p,"a","c",(1,2)), "wrong_config")


if __name__ == "__main__":
    unittest.main()
