import unittest

import numpy as np
from object_meter import ObjectMeter
from sizing import NotReady, STABLE_FRAMES
from test_free_meter import BG, K, X, Y


def bottle(width=0.12):
    u, v = (X - 320) * 0.8 / 610, (Y - 240) * 0.8 / 610
    mask = (np.abs(v) < 0.14) & (np.abs(u) < np.where(v < -0.07, 0.024, width / 2))
    return np.where(mask, 0.8, BG).astype("f")


def sphere():
    norm = 1 + ((X - 320) ** 2 + (Y - 240) ** 2) / 610**2
    delta = 0.8**2 - norm * (0.8**2 - 0.1**2)
    return np.where(
        delta >= 0, (0.8 - np.sqrt(np.maximum(delta, 0))) / norm, BG
    ).astype("f")


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.m = ObjectMeter(K)
        self.m.calibrate([BG])

    def hold(self, d):
        for _ in range(STABLE_FRAMES):
            self.m.update(d)
        self.m.advance()

    def test_curved_surface(self):
        self.hold(sphere())
        self.assertIsNone(self.m.result)
        np.testing.assert_allclose(self.m.front, [0.20, 0.20], atol=0.01)

    def test_indented_shape(self):
        self.hold(bottle())
        self.hold(bottle(0.08))
        np.testing.assert_allclose(
            self.m.result.dimensions, [0.12, 0.08, 0.28], atol=0.005
        )
        self.m.reset()
        self.assertIsNone(self.m.front)

    def test_sleeve(self):
        frame = bottle()
        frame[310:, 300:340] = 0.8
        with self.assertRaises(NotReady):
            self.m.detect(frame)
        self.m.select((240, 110), (400, 347))
        np.testing.assert_allclose(
            self.m.detect(frame).dimensions, [0.12, 0.28], atol=0.005
        )

    def test_side_with_small_edge_jitter(self):
        self.hold(bottle())
        for i in range(16):
            self.m.update(bottle(0.08 + 0.004 * (-1) ** i))
        self.assertIsNotNone(self.m.result)
        np.testing.assert_allclose(
            self.m.result.dimensions, [0.12, 0.08, 0.28], atol=0.005
        )

    def test_manual_side_before_automatic_lock(self):
        self.hold(bottle())
        self.m.update(bottle(0.08))
        self.assertIsNone(self.m.section)
        self.m.advance()
        np.testing.assert_allclose(
            self.m.result.dimensions, [0.12, 0.08, 0.28], atol=0.005
        )

    def test_lost_or_wrong_height_does_not_reuse_previous_side(self):
        self.hold(bottle())
        self.m.update(bottle(0.08))
        for invalid in (BG, sphere()):
            with self.assertRaises(NotReady):
                self.m.update(invalid)
            self.m.advance()
            self.assertIsNone(self.m.result)
        self.assertIn("cm", self.m.height_warning)
        self.m.update(bottle(0.08))
        self.m.advance()
        self.assertIsNotNone(self.m.result)

    def test_side_shift_away_from_crosshair(self):
        self.hold(bottle())
        d = bottle(0.08)
        moved = BG.copy()
        moved[:, 130:] = np.where(d[:, :-130] < 1, 0.8, moved[:, 130:])
        self.hold(moved)
        np.testing.assert_allclose(
            self.m.result.dimensions, [0.12, 0.08, 0.28], atol=0.005
        )

    def test_missing_background_and_empty_frame(self):
        self.m.calibrate([BG * 0])
        with self.assertRaises(NotReady):
            self.m.detect(BG * 0)
        d = bottle()
        d[d > 1] = 0
        self.hold(d)
        with self.assertRaises(NotReady):
            self.hold(sphere())
        self.assertIsNone(self.m.result)
