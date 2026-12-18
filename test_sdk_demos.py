import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyrealsense2 as rs

from grabcuts import comparison, refine_foreground
from sdk_demos import Examples, distance_cm, remove_background
from sdk_detector import detect
from sdk_sensors import Latency, Motion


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


class ExtraDemoTests(unittest.TestCase):
    def test_no_imu(self):
        motion = Motion()
        motion.start(SimpleNamespace(sensors=[]))
        self.assertIn("IMU非搭載", motion.draw(None, "D415")[1])

    def test_motion_integrates_gyro_and_corrects_tilt(self):
        motion = Motion()
        motion.update(rs.stream.accel, 0, np.array([0, -9.81, 0]))
        for t in range(0, 1001, 10):
            motion.update(rs.stream.gyro, t, np.array([0, np.pi / 2, 0]))
        np.testing.assert_allclose(motion.rotation[:, 2], [1, 0, 0], atol=1e-6)
        motion.update(rs.stream.accel, 1010, np.array([9.81, 0, 0]))
        self.assertLess(motion.rotation[1, 0], 0)

    def test_marker_matched_once_and_expires(self):
        demo = Latency()
        rgb = SimpleNamespace(frame_timestamp_domain=rs.timestamp_domain.hardware_clock)
        with patch("sdk_sensors.monotonic", side_effect=[10, 10, 10.075, 10.1, 12]):
            image, _ = demo.draw(np.zeros((480, 640, 3), np.uint8))
            self.assertEqual(demo.displayed(rgb), "")
            demo.draw(image)
            demo.draw(image)
            np.testing.assert_allclose(demo.samples, [75])
            demo.draw(image)
            self.assertFalse(demo.samples)

    def test_detection_scale_and_threshold(self):
        raw = np.zeros((1, 3549, 85), np.float32)
        raw[0, 530, 4:6] = [0.8, 0.75]
        color = np.zeros((480, 640, 3), np.uint8)

        def model(blob):
            self.assertEqual(blob.shape, (1, 3, 416, 416))
            return [raw]

        image, count = detect(model, color, 0.4)
        self.assertEqual(count, 1)
        self.assertTrue(image[117, 117].any())
        self.assertEqual(detect(model, color, 0.7)[1], 0)
