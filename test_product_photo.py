import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from product_photo import ProductPhotos


def read(path):
    return cv2.imdecode(
        np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED
    )


class ProductPhotoTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((480, 640), "uint8")
        cv2.circle(self.mask, (320, 240), 78, 1, -1)
        cv2.circle(self.mask, (320, 240), 23, 0, -1)
        self.rgb = np.full((1080, 1440, 3), (28, 100, 61), "uint8")
        self.rgb[
            cv2.resize(self.mask, (1440, 1080), interpolation=cv2.INTER_NEAREST_EXACT)
            != 0
        ] = (230, 53, 9)
        self.photos = ProductPhotos()

    def test_original_transparency_and_white(self):
        with tempfile.TemporaryDirectory() as root:
            self.photos.take(Path(root) / "商品", "front", self.rgb, self.mask)
            self.assertIsNone(self.photos.error)
            folder = self.photos.folder
            png = read(folder / "front_transparent.png")
            white = read(folder / "front_white.jpg")
            original = read(folder / "front_original.jpg")
            h, w, c = png.shape
            self.assertEqual((w, c), (h, 4))
            self.assertEqual(png[0, 0, 3], 0)
            self.assertEqual(png[h // 2, w // 2, 3], 0)
            np.testing.assert_array_equal(png[h // 2, w // 2 + 100], [9, 53, 230, 255])
            np.testing.assert_allclose(white[h // 2, w // 2], [255] * 3, atol=2)
            np.testing.assert_allclose(original[5, 5], [61, 100, 28], atol=4)
            self.assertGreater(w, 350)

    def test_one_file_set_per_view(self):
        with tempfile.TemporaryDirectory() as root:
            for view in ("front", "front", "side", "side"):
                self.photos.take(root, view, self.rgb, self.mask)
            self.assertEqual(len(list(self.photos.folder.iterdir())), 6)
            self.assertEqual(list(self.photos.previews), ["front", "side"])
            self.assertEqual(len(list(Path(root).iterdir())), 1)

    def test_empty_mask(self):
        with tempfile.TemporaryDirectory() as root:
            self.photos.take(root, "top", self.rgb, self.mask * 0)
            self.assertTrue(self.photos.error)
            self.assertFalse(list(Path(root).iterdir()))
