import unittest

import numpy as np

from corner_meter import CornerMeter
from sizing import NotReady, STABLE_FRAMES
from test_free_meter import BG, K, X, Y, view


def carton(angle=40, shift=0, width=0.32, length=0.21, height=0.15):
    a = np.deg2rad(angle)
    frame = BG.copy()
    u = (X - 320) / 610
    frame[260:390, 305:335] = 1.05
    for slope, limit in [
        (-np.tan(a), -width * np.cos(a)),
        (1 / np.tan(a), length * np.sin(a)),
    ]:
        z = (0.68 - shift * slope) / (1 - u * slope)
        ratio = (u * z - shift) / limit
        mask = (ratio >= 0) & (ratio <= 1) & (np.abs((Y - 240) * z / 610) <= height / 2)
        frame[mask] = z[mask]
    return frame


class CornerTests(unittest.TestCase):
    def setUp(self):
        self.m = CornerMeter(K)
        self.m.calibrate([BG])

    def test_single_view(self):
        rng = np.random.default_rng(123)
        for angle in [32, 45, 54]:
            with self.subTest(angle=angle):
                self.m.reset()
                frame = carton(angle, 0.01)
                for _ in range(STABLE_FRAMES):
                    box = self.m.update(
                        frame + rng.normal(0, 0.001, frame.shape).astype("f")
                    )
                np.testing.assert_allclose(
                    box.dimensions, [0.32, 0.21, 0.15], atol=0.005
                )
                self.assertEqual(box.outline.shape, (6, 2))

    def test_reject_incomplete(self):
        for depth in [BG, view(0.32, 0.15, 0.75), carton(height=0.55), carton(12)]:
            with self.assertRaises(NotReady):
                self.m.update(depth)
