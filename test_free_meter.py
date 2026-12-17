import unittest

import numpy as np

from free_meter import FreeMeter
from sizing import NotReady, STABLE_FRAMES


K = np.array([[610.0, 0, 320], [0, 610.0, 240], [0, 0, 1]])
Y, X = np.indices((480, 640))
BG = np.where(X < 370, 1.4, 2.1).astype("f")


def view(width, height, z, angle=0, hand=True):
    a = np.deg2rad(angle)
    u = (X - 320) / 610
    d = z / (1 + u * np.tan(a))
    inside = (np.abs(u * d / np.cos(a)) <= width / 2) & (
        np.abs((Y - 240) * d / 610) <= height / 2
    )
    frame = BG.copy()
    if hand:
        frame[240:, 295:345] = z + 0.09
    frame[inside] = d[inside]
    return frame


class FreeTests(unittest.TestCase):
    def setUp(self):
        self.m = FreeMeter(K)
        self.m.calibrate([BG])
        self.front = view(0.32, 0.15, 0.75, 6)
        self.side = view(0.21, 0.15, 0.88, -5)

    def hold(self, depth):
        rng = np.random.default_rng(42)
        for _ in range(STABLE_FRAMES):
            box = self.m.update(depth + rng.normal(0, 0.001, depth.shape).astype("f"))
        return box

    def test_two_faces(self):
        self.assertIsNone(self.hold(self.front))
        self.assertEqual(self.m.phase, "回転待ち")
        self.assertIsNone(self.hold(self.front))
        for _ in range(5):
            self.m.update(BG)
        box = self.hold(self.side)
        np.testing.assert_allclose(box.dimensions, [0.32, 0.21, 0.15], atol=0.003)
        self.assertIs(self.m.update(BG), box)
        self.m.reset()
        self.assertIsNone(self.m.result)
        self.assertEqual(self.m.phase, "正面")

    def test_missing_background_requires_explicit_transition(self):
        bg = BG.copy()
        bg[140:340, 180:460] = 0
        self.m.calibrate([bg])
        self.hold(self.front)
        for _ in range(10):
            self.m.update(bg)
        self.assertEqual(self.m.phase, "回転待ち")
        self.m.advance()
        box = self.hold(self.side)
        np.testing.assert_allclose(box.dimensions, [0.32, 0.21, 0.15], atol=0.003)

    def test_mismatch(self):
        self.hold(self.front)
        self.m.advance()
        with self.assertRaises(NotReady):
            self.hold(view(0.15, 0.21, 0.8))
        self.assertIsNone(self.m.result)

    def test_bad_input(self):
        for frame in [BG, BG * 0, view(0.8, 0.15, 0.65), view(0.21, 0.15, 1.36)]:
            with self.assertRaises(NotReady):
                self.m.update(frame)
        with self.assertRaises(NotReady):
            self.m.calibrate([BG * 0])
