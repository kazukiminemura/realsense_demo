from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import trimesh

from object_meter import ObjectMeter
from object_model import reconstruct, save_model, preview
from test_free_meter import BG, K, X, Y
from test_object_meter import bottle, sphere


class AutoTests(unittest.TestCase):
    def setUp(self):
        self.m = ObjectMeter(K)
        self.m.calibrate([BG])

    def feed(self, d):
        for _ in range(20):
            self.m.update(d)

    def test_auto_and_files(self):
        self.feed(bottle())
        self.feed(bottle())
        self.assertIsNone(self.m.result)
        self.feed(bottle(0.08))
        dims = self.m.result.dimensions
        np.testing.assert_allclose(dims, [0.12, 0.08, 0.28], atol=0.005)
        model = reconstruct(self.m.front_mask, self.m.side_mask, dims)
        self.assertTrue(model.is_watertight)
        self.assertGreater(np.std(preview(model, 0.3)), 10)
        with tempfile.TemporaryDirectory() as tmp:
            folder = save_model(model, Path(tmp))
            for ext in ("obj", "glb", "stl"):
                mesh = trimesh.load(folder / f"model.{ext}", force="mesh")
                np.testing.assert_allclose(
                    mesh.extents,
                    dims[[0, 2, 1]] * (1000 if ext == "stl" else 1),
                    atol=0.0001,
                )
        self.m.reset()
        self.assertIsNone(self.m.front_mask)

    def test_symmetric_manual_fallback(self):
        self.feed(sphere())
        self.feed(sphere())
        self.assertIsNone(self.m.result)
        self.m.advance()
        model = reconstruct(
            self.m.front_mask, self.m.side_mask, self.m.result.dimensions
        )
        self.assertLess(model.volume / np.prod(model.extents), 0.68)

    def test_rotating_cylinder(self):
        # Ray intersections with a patterned cylinder, whose width never changes.
        u = (X - 320) / 610
        disc = 0.8**2 - (1 + u * u) * (0.8**2 - 0.1**2)
        z = (0.8 - np.sqrt(np.maximum(0, disc))) / (1 + u * u)
        valid = (disc > 0) & (np.abs((Y - 240) * z / 610) < 0.13)
        d = np.where(valid, z, BG).astype("f")
        texture = np.random.default_rng(1).integers(0, 255, (480, 700), dtype="uint8")
        texture = cv2.GaussianBlur(texture, (5, 5), 1)
        phi = np.arctan2(z * u, 0.8 - z)
        for angle in [0] * 19 + list(range(3, 91, 3)):
            color = texture[
                Y, np.rint((phi - np.radians(angle)) * 80).astype(int) % 700
            ]
            rgb = cv2.cvtColor(
                np.where(valid, color, 0).astype("uint8"), cv2.COLOR_GRAY2RGB
            )
            self.assertIsNone(self.m.update(d, rgb))
        for _ in range(16):
            self.m.update(d, rgb)
        self.assertIsNotNone(self.m.result)
        self.assertGreater(abs(self.m.turn.angle), 72)
