"""Find the nearest foreground cluster in mirrored D415 depth frames."""

import cv2
import numpy as np
import pyrealsense2 as rs


class HandTracker:
    def __init__(self):
        self.samples = []
        self.background = None
        self.mask = np.zeros((120, 160), np.uint8)
        self.point = None

    def update(self, depth):
        d = depth[::4, ::-4]
        self.point = None
        if self.background is None:
            self.samples.append(d.copy())
            if len(self.samples) == 36:
                self.background = np.median(self.samples[6:], axis=0)
                self.samples.clear()
            return None
        foreground = (
            (d > 0.22)
            & (d < 1.25)
            & ((self.background == 0) | (d < self.background - 0.075))
        )
        self.mask = cv2.medianBlur(foreground.astype("uint8"), 5)
        if self.mask.sum() < 60:
            return None
        near = np.percentile(d[self.mask != 0], 8)
        region = self.mask & (d < near + 0.14)
        n, labels, stats, centers = cv2.connectedComponentsWithStats(
            region.astype("uint8")
        )
        if n <= 1:
            return None
        index = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        if stats[index, cv2.CC_STAT_AREA] < 55:
            return None
        self.point = centers[index]
        return float(np.clip((self.point[0] - 22) / 116, 0, 1))


class DepthCamera:
    def __init__(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        if not rs.context().query_devices():
            raise RuntimeError("D415 が見つかりません")
        self.pipeline.start(config)

    def read(self):
        frames = self.pipeline.poll_for_frames()
        if frames:
            frame = frames.get_depth_frame()
            if frame:
                return np.asanyarray(frame.get_data()).astype("f") * frame.get_units()
        return None

    def close(self):
        self.pipeline.stop()
