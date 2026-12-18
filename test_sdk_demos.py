import unittest
from types import SimpleNamespace

import numpy as np
import pyrealsense2 as rs

from sdk_demos import Examples, distance_cm, remove_background
from grabcuts import comparison, refine_foreground


class DemoTests(unittest.TestCase):
    def test_grabcut_recovers_missing_edge_without_filling_gap(self):
        color = np.full((160, 240, 3), 30, "uint8")
        color[20:140, 50:190] = (60, 170, 210)
        color[20:55, 105:135] = 30
        meters = np.where(color[:, :, 0] == 60, 0.8, 2).astype("f")
        meters[:, 48:58] = 0
        result = comparison(color, meters, 1)
        np.testing.assert_array_equal(
            result[:, :240], remove_background(color, meters, 1)
        )
        np.testing.assert_array_equal(result[80, 240 + 54], color[80, 54])
        np.testing.assert_array_equal(result[30, 240 + 120], result[30, 120])

    def test_grabcut_empty_and_uniform_depth(self):
        color = np.zeros((100, 120, 3), "uint8")
        for distance, expected in [(0, 0), (0.8, 1), (2, 0)]:
            meters = np.full(color.shape[:2], distance, "f")
            self.assertTrue((refine_foreground(color, meters, 1) == expected).all())

    def test_distance_includes_depth_difference(self):
        intr = rs.intrinsics()
        intr.fx = intr.fy = 100
        intr.ppx = intr.ppy = 0
        intr.model = rs.distortion.none
        meters = np.ones((1, 31), "f")
        meters[0, 0] = 0.6
        self.assertAlmostEqual(
            distance_cm(intr, meters, [(0, 0), (30, 0)]), 50, places=4
        )

    def test_clip_excludes_invalid_and_distant_pixels(self):
        color = np.full((1, 3, 3), 255, "uint8")
        out = remove_background(color, np.array([[0, 1, 1.01]]), 1)
        np.testing.assert_array_equal(out[0, 1], color[0, 1])
        self.assertTrue((out[0, [0, 2]] != 255).all())
        self.assertTrue((color == 255).all())

    def test_switch_resets_measurement_and_alignment(self):
        demo = Examples(SimpleNamespace(align=None))
        demo.select(1)
        demo.adjust(1)
        self.assertTrue(demo.reverse)
        demo.select(3)
        self.assertFalse(demo.reverse)
        demo.pair.append((3, 5))
        demo.select(3)
        self.assertEqual(demo.pair, [])
        demo.select(5)
        demo.adjust(-10)
        self.assertEqual(demo.count, 1)
        demo.adjust(10)
        self.assertEqual(demo.count, 4)
