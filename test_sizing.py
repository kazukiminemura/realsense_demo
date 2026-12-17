import unittest

import numpy as np

from sizing import Meter, NotReady, STABLE_FRAMES
from measure import values

K = np.array([[610.0, 0, 320], [0, 610.0, 240], [0, 0, 1]])


def scene(angle=0, tilt=0, shift=0):
    """Ray/plane intersections for a 32 x 21 x 15 cm carton."""
    y, x = np.indices((480, 640))
    rays = np.stack(((x - 320) / 610, (y - 240) / 610, np.ones_like(x)), axis=-1)
    a, t = np.radians([angle, tilt])
    normal = np.array([np.sin(t), 0, np.cos(t)])
    base = 0.9 / (rays @ normal)
    top = 0.75 / (rays @ normal)
    u = top * (rays @ np.array([np.cos(t), 0, -np.sin(t)])) + 0.75 * np.tan(t) - shift
    v = top * rays[:, :, 1]
    mask = (np.abs(u * np.cos(a) + v * np.sin(a)) < 0.16) & (
        np.abs(v * np.cos(a) - u * np.sin(a)) < 0.105
    )
    return base.astype("f"), np.where(mask, top, base).astype("f")


class SizingTests(unittest.TestCase):
    def setUp(self):
        self.m = Meter(K)
        self.table, self.box = scene()
        self.m.calibrate([self.table])

    def test_rotation_and_noise(self):
        rng = np.random.default_rng(22)
        for angle, tilt in [(0, 0), (25, 7), (60, -12), (90, 3)]:
            with self.subTest(angle=angle, tilt=tilt):
                base, d = scene(angle, tilt)
                self.m.calibrate(
                    [base + rng.normal(0, 0.002, d.shape) for _ in range(3)]
                )
                noisy = d + rng.normal(0, 0.002, d.shape)
                noisy[rng.random(d.shape) < 0.025] = 0
                measured = self.m.detect(noisy.astype("f")).dimensions
                np.testing.assert_allclose(measured, [0.32, 0.21, 0.15], atol=0.003)

    def test_empty_multiple_clipped_and_moved_table(self):
        multiple = self.box.copy()
        multiple[100:175, 70:130] = 0.82
        for d in (
            self.table,
            multiple,
            scene(shift=0.23)[1],
            self.box + 0.06,
            self.box * 0,
        ):
            with self.assertRaises(NotReady):
                self.m.update(d)

    def test_motion_restarts_confirmation(self):
        for _ in range(STABLE_FRAMES - 1):
            self.assertIsNone(self.m.update(self.box))
        moved = scene(shift=0.03)[1]
        self.assertIsNone(self.m.update(moved))
        for _ in range(STABLE_FRAMES - 1):
            result = self.m.update(moved)
        self.assertIsNotNone(result)
        with self.assertRaises(NotReady):
            self.m.update(self.table)
        self.assertEqual(len(self.m.history), 0)

    def test_boundary_and_shift(self):
        for length in [0.299, 0.301]:
            self.assertEqual(values(np.array([length, 0.2, 0.1]))[-1], "要確認")
        self.assertEqual(values(np.array([0.32, 0.21, 0.15]))[-1], "80")
        with self.assertRaises(NotReady):
            self.m.detect(self.box + 0.008)

    def test_bad_calibration(self):
        for d in (self.table * 0, scene(tilt=36)[0], self.box):
            with self.assertRaises(NotReady):
                self.m.calibrate([d])
