"""Run with the Object Selection runtime. No weights or network needed."""
import runpy
import unittest
from pathlib import Path

import numpy as np

isolate = runpy.run_path(str(Path(__file__).parents[1] / "src/select_hq.py"))["isolate_subject"]


class SubjectTest(unittest.TestCase):
    def test_bystander_does_not_steal_target(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[5:55, 0:50] = 1
        mask[50:55, 60:64] = 1
        subject = isolate(mask, [56, 46, 69, 60])
        self.assertEqual(subject.sum(), 20)
        self.assertEqual(subject[52, 62], 1)

    def test_background_spill_rejected(self):
        mask = np.ones((80, 80), np.uint8)
        self.assertIsNone(isolate(mask, [32, 20, 48, 40]))

    def test_small_target_at_frame_edge(self):
        mask = np.zeros((40, 40), np.uint8)
        mask[:4, :4] = 1
        self.assertEqual(isolate(mask, [0, 0, 6, 6]).sum(), 16)
        self.assertIsNone(isolate(mask, [5, 5, 5, 5]))


if __name__ == "__main__":
    unittest.main()
