"""Run with the private SAM 3.1 interpreter. No checkpoint or network needed."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np

spec = importlib.util.spec_from_file_location("worker", Path(__file__).parents[1] / "src" / "sam31.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class Edges(unittest.TestCase):
    def test_independent_parts_and_openings_survive_a_single_polygon(self):
        a = np.zeros((100, 200), dtype=np.float32)
        a[5:90, 10:110] = 1
        a[25:70, 30:90] = 0
        a[10:20, 140:150] = 1
        a[55:80, 165:185] = 1
        p = np.float32(worker.trace(a)) * [200, 100]
        ring = np.float32(p)
        for sample in [(15, 22), (145, 15), (172, 68)]:
            self.assertGreater(cv.pointPolygonTest(ring, sample, False), 0)
        for sample in [(53, 33), (154, 49)]:
            self.assertLess(cv.pointPolygonTest(ring, sample, False), 0)

    def test_uncertain_edge_follows_colour_even_at_same_luminance(self):
        rgb = np.zeros((64, 120, 3), np.uint8)
        rgb[:, :60] = [255, 0, 0]
        rgb[:, 60:] = [0, 130, 0]
        logits = np.tile(np.clip((61.5 - np.arange(120)) / 4, -2, 2), (64, 1)).astype(np.float32)
        result = worker.edge(rgb, logits)
        self.assertGreater(result[30, 59], result[30, 60] + 0.3)
        self.assertTrue(np.isfinite(result).all())
        self.assertLess(np.count_nonzero(result[:, 60:] > 0.5), np.count_nonzero(logits[:, 60:] > 0))

    def test_confident_thin_finger_is_preserved(self):
        a = np.full((64, 96), -5, np.float32)
        a[12:56, 47:50] = 5
        rgb = np.zeros((*a.shape, 3), np.uint8)
        rgb[a > 0] = [220, 163, 98]
        self.assertTrue((worker.edge(rgb, a)[20:47, 48] > 0.5).all())


class Crossings(unittest.TestCase):
    def test_foreground_fragments_reconnect_only_inside_group(self):
        rgb = np.full((160, 220, 3), 50, np.uint8)
        seed = np.zeros(rgb.shape[:2], np.float32)
        seed[40:120, 20:95] = 1
        seed[40:120, 150:190] = 1
        rgb[seed > 0] = [188, 144, 76]
        recovery = worker.Crossing(rgb, seed)
        # Two identical narrow extensions. Only one lies between selected subjects.
        rgb[70:85, 95:129] = rgb[70:85, 190:218] = [188, 144, 76]
        restored = recovery.recover(rgb, seed)
        self.assertGreater(restored[75, 110], 0.5)
        self.assertLess(restored[75, 205], 0.5)
        self.assertLess(restored[75, 140], 0.5)
        self.assertFalse(recovery.recover(rgb, seed * 0).any())

    def test_common_background_colour_cannot_grow_the_selection(self):
        rgb = np.full((120, 140, 3), 127, np.uint8)
        alpha = np.zeros(rgb.shape[:2], np.float32)
        alpha[20:100, 20:60] = 1
        alpha[20:100, 63:120] = 1
        np.testing.assert_equal(worker.Crossing(rgb, alpha).recover(rgb, alpha), alpha)


class LostTrack(unittest.TestCase):
    def setUp(self):
        self.obj = worker.Subject.__new__(worker.Subject)
        self.obj.bank = {"frame_image": np.zeros((1, 1))}
        self.obj.prompt = {}
        self.obj.mask = np.full((32, 32), -3, np.float32)
        self.obj.mask[10:26, 10:22] = 3
        self.obj.missing = 0
        self.obj.first = False

    def update(self, reliable):
        out = {"scores": np.array([-2.]), "masks": np.zeros((1, 1, 32, 32))}
        with patch.object(worker, "infer", return_value=out):
            self.obj.update([None, None], {}, self.obj.mask.copy(), np.full((32, 32), reliable))

    def test_brief_dropout_uses_motion_without_updating_model_memory(self):
        original = self.obj.bank
        self.update(True)
        self.assertGreater(self.obj.mask[18, 16], 0)
        self.assertIs(original, self.obj.bank)
        for _ in range(3):
            self.update(True)
        self.assertFalse((self.obj.mask > 0).any())

    def test_changed_background_does_not_keep_a_ghost(self):
        self.update(False)
        self.assertFalse((self.obj.mask > 0).any())


if __name__ == "__main__":
    unittest.main()
