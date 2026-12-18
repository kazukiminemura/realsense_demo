import unittest

import cv2
import numpy as np

from object_meter import ObjectMeter
from object_model import reconstruct
from test_free_meter import BG, K, X, Y


def package(width, height, hand=False, gap=False):
    target = (np.abs(X - 320) < width / 2) & (np.abs(Y - 240) < height / 2)
    pixels = np.full((*BG.shape, 3), (100, 120, 150), np.uint8)
    depth = BG.copy()
    if hand:
        fingers = (np.abs(X - 330) < 16) & (Y >= 240) & (Y < 402)
        depth[fingers] = 0.8
        pixels[fingers] = (203, 141, 119)
    pixels[target] = (12, 35, 80)
    depth[target] = 0.8
    if gap:
        depth[target & (abs(X - 338) < 3)] = 0
    return depth, pixels, target


def plush(scale=1.0):
    depth = BG.copy()
    rgb = np.full((*BG.shape, 3), 40, "uint8")
    target = np.zeros_like(BG, bool)

    def part(x, y, a, b, z, color):
        r = (((X - 320) / scale - x) / a) ** 2 + ((Y - y) / b) ** 2
        inside = r <= 1
        target[inside] = True
        depth[inside] = z + 0.035 * r[inside]
        rgb[inside] = color

    for sign in (-1, 1):
        part(sign * 37, 122, 13, 46, 0.92, (250, 150, 170))
        part(sign * 79, 250, 44, 16, 0.88, (120, 80, 50))
        part(sign * 37, 333, 28, 33, 0.78, (150, 100, 50))
    part(0, 266, 58, 68, 0.76, (225, 195, 170))
    part(0, 175, 66, 55, 0.81, (210, 165, 115))
    depth[target & ((Y < 86) | (abs(Y - 143) <= 4))] = 0
    return depth, rgb, target


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.m = ObjectMeter(K)
        self.m.calibrate([BG])

    def hold(self, width, height, **options):
        d, rgb, target = package(width, height, **options)
        for _ in range(20):
            self.m.update(d, rgb)
        return target

    def test_remove_touching_hand_and_bridge_gap(self):
        target = self.hold(168, 106, hand=True, gap=True)
        mask = self.m.product_mask > 0
        self.assertGreater(np.count_nonzero(mask & target) / target.sum(), 0.95)
        self.assertFalse(mask[380, 330])
        np.testing.assert_allclose(self.m.front, [0.22, 0.138], atol=0.006)

    def test_plush_ears_paws_and_recesses(self):
        for scale in (1, 0.6):
            d, rgb, target = plush(scale)
            for _ in range(13):
                self.m.update(d, rgb)
            mask = self.m.product_mask > 0
            self.assertGreater((mask & target).sum() / (mask | target).sum(), 0.97)
            self.assertTrue(mask[81, round(320 + 37 * scale)])
            self.assertFalse(mask[100, 320])
            self.assertFalse(mask[345, 320])
        np.testing.assert_allclose(
            self.m.result.dimensions, [0.366, 0.220, 0.424], atol=0.009
        )

    def test_guided_flat_plush_keeps_thin_parts_and_excludes_clutter(self):
        d, rgb, target = plush()
        d[target & (d > 0)] = 0.8
        d[~target & (Y < 130)] = 0
        d[230:265, 450:475] = 0.8
        self.m.select((180, 65), (480, 380))
        self.m.update(d, rgb)
        mask = self.m.product_mask > 0
        self.assertTrue(mask[82, 357])
        self.assertFalse(self.m.mask[82, 357])
        self.assertFalse(mask[100, 340])
        self.assertFalse(mask[245, 460])
        self.assertGreater((mask & target).sum() / (mask | target).sum(), 0.97)

    def test_common_width_turned_vertical(self):
        self.hold(168, 106)
        self.hold(55, 168)
        self.assertEqual(self.m.shared, (0, 1))
        dims = self.m.result.dimensions
        np.testing.assert_allclose(dims, [0.22, 0.072, 0.138], atol=0.006)
        mesh = reconstruct(
            self.m.front_mask, self.m.side_mask, dims, shared_axis=self.m.shared[0]
        )
        np.testing.assert_allclose(mesh.extents, dims[[0, 2, 1]], atol=0.001)

    def test_same_face_rotated_in_plane(self):
        self.hold(168, 106)
        self.hold(106, 168)
        self.assertIsNone(self.m.result)

    def test_close_to_background_and_tilted(self):
        d, rgb, target = package(168, 106)
        transform = cv2.getRotationMatrix2D((320, 240), 8, 1)
        mask = cv2.warpAffine(target.astype("uint8"), transform, (640, 480)) != 0
        rgb = cv2.warpAffine(rgb, transform, (640, 480))
        d = np.where(mask, 0.8, 0.855).astype("f")
        self.m.calibrate([np.full_like(d, 0.855)])
        for _ in range(15):
            self.m.update(d, rgb)
        np.testing.assert_allclose(self.m.front, [0.22, 0.138], atol=0.006)

    def test_height_horizontal(self):
        self.hold(168, 106)
        self.hold(106, 55)
        self.assertEqual(self.m.shared, (1, 0))
        np.testing.assert_allclose(
            self.m.result.dimensions, [0.22, 0.072, 0.138], atol=0.006
        )
