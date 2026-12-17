"""Measure visible extents of irregular objects without a support plane."""

import cv2
import numpy as np

from free_meter import BackgroundMeter
from sizing import Box, MARGIN, NotReady


class ObjectMeter(BackgroundMeter):
    def reset(self):
        super().reset()
        self.crop = None
        self.section = None

    def calibrate(self, frames):
        # Even with distant or untextured backgrounds, newly valid depth is useful.
        self.reset()
        self.background = np.median(frames, axis=0)
        self.missing = np.mean(np.asarray(frames) == 0, axis=0) >= 0.9

    def select(self, start, end):
        x1, x2 = sorted((start[0], end[0]))
        y1, y2 = sorted((start[1], end[1]))
        if x2 - x1 < 12 or y2 - y1 < 12:
            self.crop = None
        else:
            self.crop = (
                max(0, x1),
                max(0, y1),
                min(self.area.shape[1], x2),
                min(self.area.shape[0], y2),
            )
        self.history.clear()
        self.section = None

    def detect(self, depth):
        fg = self.foreground(depth)
        h, w = depth.shape
        x1, y1, x2, y2 = self.crop or (MARGIN, MARGIN, w - MARGIN, h - MARGIN)
        mask = fg[y1:y2, x1:x2]
        z = depth[y1:y2, x1:x2]
        clean = cv2.medianBlur(np.where(mask, z, 0).astype("f"), 3)
        # Nearby pixels with a large depth jump belong to separate surfaces.
        ys, xs = np.nonzero(clean)
        if len(xs) < 180:
            raise NotReady("物を中央にかざしてください。背景から10 cm以上離します")
        dist = (xs - (x2 - x1) // 2) ** 2 + (ys - (y2 - y1) // 2) ** 2
        nearest = np.argmin(dist)
        seed = (int(xs[nearest]), int(ys[nearest]))
        if dist[nearest] > max(40, min(x2 - x1, y2 - y1) // 5) ** 2:
            raise NotReady(
                "物を中央に移動するか、測りたい部分をドラッグで囲んでください"
            )
        filled = np.zeros((clean.shape[0] + 2, clean.shape[1] + 2), np.uint8)
        cv2.floodFill(
            clean, filled, seed, 0.0, 0.026, 0.026, flags=8 | cv2.FLOODFILL_MASK_ONLY
        )
        region = filled[1:-1, 1:-1]
        contours, _ = cv2.findContours(
            region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        outline = max(contours, key=cv2.contourArea).reshape(-1, 2) + np.array(
            [x1, y1], dtype="i"
        )
        x, y, width, height = cv2.boundingRect(outline)
        if min(x, y, w - x - width, h - y - height) <= MARGIN + 2:
            raise NotReady(
                "物全体を白枠に収めてください。手が映る場合は物だけをドラッグで囲みます"
            )
        valid = (region != 0) & mask & (np.abs(clean - z) < 0.015)
        if valid.sum() < 180 or min(width, height) < 7:
            raise NotReady("物をもう少し近づけてください")
        points = self.rays[y1:y2, x1:x2, :2][valid] * z[valid, None]
        low, high = np.percentile(points, [0.15, 99.85], axis=0)
        spans = high - low
        if min(spans) < 0.01:
            raise NotReady("輪郭を検出できません。角度を変えてください")
        return Box(spans, outline)

    def advance(self):
        if self.section is not None and self.front is None:
            self.front = self.section.dimensions
            self.section = None
            self.phase = "側面"
            self.select((0, 0), (0, 0))
        elif self.section is not None and self.front is not None:
            side = self.section.dimensions
            self.result = Box(
                np.array([self.front[0], side[0], max(self.front[1], side[1])]),
                self.section.outline,
            )

    def update(self, depth):
        if self.result is not None:
            return self.result
        self.section = None
        self.section = super().update(depth)
        if self.front is None or self.section is None:
            return None
        side = self.section.dimensions
        if abs(side[1] - self.front[1]) > max(0.012, self.front[1] * 0.1):
            self.history.clear()
            self.section = None
            raise NotReady(
                "正面と高さが違います。上下を変えず、同じ物の側面を映してください"
            )
        return None
