import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from scanner import Scan, TrackingError, export


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
        self.scan = Scan(self.k, (240, 320), 0.6)
        rng = np.random.default_rng(1)
        self.rgb = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        self.depth = np.full((240, 320), 0.9, dtype="f")
        self.depth[95:145, 130:190] = 0.75

    def test_lateral_motion(self):
        for i in range(6):
            # 15 mm translation per step: 5 pixels on the back wall, 6 on the target.
            rgb = np.roll(self.rgb, 5 * i, axis=1)
            rgb[95:145, 130 + 6 * i : 190 + 6 * i] = self.rgb[95:145, 130:190]
            self.assertTrue(self.scan.add(rgb, np.roll(self.depth, 6 * i, axis=1)))
        np.testing.assert_allclose(self.scan.pose[:3, 3], [0.075, 0, 0], atol=0.004)
        self.assertEqual(self.scan.count, 6)
        self.assertGreater(len(self.scan.points()[0]), 1000)
        self.assertLess(
            len(self.scan.mesh(True).triangles), len(self.scan.mesh().triangles)
        )

    def test_orbit(self):
        # Render a textured plane at 0.9 m from five camera angles.
        depth = np.full_like(self.depth, 0.9)
        y, x = np.indices(depth.shape)
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(self.k).T
        for angle in np.deg2rad([0, 2, 4, 6, 8]):
            rotation = cv2.Rodrigues(np.array([0.0, angle, 0.0]))[0]
            center = np.array([0.0, 0.0, 0.9])
            translation = center - rotation @ center
            homography = (
                self.k
                @ (rotation + np.outer(translation, [0, 0, 1 / 0.9]))
                @ np.linalg.inv(self.k)
            )
            image = cv2.warpPerspective(self.rgb, homography, (320, 240))
            normal = rotation[:, 2]
            d = ((normal @ center) / (rays @ normal)).astype("f")
            self.assertTrue(self.scan.add(image, d))
        np.testing.assert_allclose(self.scan.pose[:3, :3], rotation, atol=0.015)
        np.testing.assert_allclose(self.scan.pose[:3, 3], translation, atol=0.015)

    def test_invalid_duplicate_and_lost_frames(self):
        with self.assertRaises(TrackingError):
            self.scan.add(self.rgb, self.depth * 0)
        self.scan.add(self.rgb, self.depth)
        self.assertFalse(self.scan.add(self.rgb, self.depth))
        with self.assertRaises(TrackingError):
            self.scan.add(self.rgb, self.depth + 1)
        with self.assertRaises(TrackingError):
            self.scan.add(self.rgb * 0, self.depth)
        self.assertEqual(self.scan.count, 1)
        np.testing.assert_array_equal(self.scan.pose, np.eye(4))

    def test_export(self):
        self.scan.add(self.rgb, self.depth)
        mesh = self.scan.mesh()
        with tempfile.TemporaryDirectory() as tmp:
            folder = export(mesh, Path(tmp))
            for ext in ("ply", "obj", "stl", "glb"):
                saved = o3d.io.read_triangle_mesh(str(folder / f"model.{ext}"))
                self.assertEqual(len(saved.triangles), len(mesh.triangles), ext)
                if ext in ("ply", "glb"):
                    self.assertTrue(saved.has_vertex_colors(), ext)
                scale = 1000 if ext == "stl" else 1
                np.testing.assert_allclose(
                    saved.get_max_bound(), mesh.get_max_bound() * scale, atol=1e-4
                )
