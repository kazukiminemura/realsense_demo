"""Measure visible extents of irregular objects without a support plane."""

import cv2
import numpy as np

from free_meter import BackgroundMeter
from sizing import Box, MARGIN, NotReady
from turn_tracker import TurnTracker


class ObjectMeter(BackgroundMeter):
    def reset(self):
        super().reset()
        self.crop = None
        self.section = None
        self.front_mask = None
        self.side_mask = None
        self.turn = TurnTracker()
        self.still = 0
        self.changed = False

    def calibrate(self, frames):
        # Even with distant or untextured backgrounds, newly valid depth is useful.
        self.reset()
        self.background = np.median(frames, axis=0)
        self.missing = np.mean(np.asarray(frames) == 0, axis=0) >= 0.9

    def select(self, start, end):
        self.turn.previous = None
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
        self.still = 0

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
        self.mask = np.zeros(depth.shape, "uint8")
        self.mask[y1:y2, x1:x2] = valid
        self.bounds = (low, spans)
        self.points = points
        self.surface = z[valid]
        return Box(spans, outline)

    def silhouette(self):
        # Map the measured surface into metric, orthographic image coordinates.
        low, spans = self.bounds
        pixels = np.clip(np.rint((self.points - low) / spans * 127), 0, 127).astype(int)
        image = np.zeros((128, 128), "uint8")
        index = pixels[:, 1], pixels[:, 0]
        image[index] = 1
        size = min(
            11,
            max(3, int(128 / min(cv2.boundingRect(self.section.outline)[2:])) * 2 + 1),
        )
        mask = cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((size, size), "uint8"))
        # Encode foreground depth per occupied cell, with zero reserved for background.
        depth = np.zeros(image.shape, "f")
        count = np.zeros_like(depth)
        np.add.at(depth, index, self.surface)
        np.add.at(count, index, 1)
        depth = cv2.GaussianBlur(depth, (0, 0), 1.5)
        count = cv2.GaussianBlur(count, (0, 0), 1.5)
        return mask * depth / np.maximum(count, 1e-7)

    def advance(self):
        if self.section is not None and self.front is None:
            self.front_mask = self.silhouette()
            self.front = self.section.dimensions
            self.section = None
            self.phase = "側面"
            self.select((0, 0), (0, 0))
        elif self.section is not None and self.front is not None:
            self.side_mask = self.silhouette()
            side = self.section.dimensions
            self.result = Box(
                np.array([self.front[0], side[0], max(self.front[1], side[1])]),
                self.section.outline,
            )

    def update(self, depth, rgb=None):
        if self.result is not None:
            return self.result
        self.section = None
        try:
            self.section = super().update(depth)
        except NotReady:
            self.still = 0
            self.turn.previous = None
            raise
        if self.front is not None:
            self.turn.observe(rgb, depth, self.rays, self.mask)
        self.still = (
            self.still + 1 if self.section is not None and not self.turn.moving else 0
        )
        if self.section is None:
            return None
        if self.front is None:
            if self.still >= 7:
                self.advance()
            return None
        side = self.section.dimensions
        if abs(side[1] - self.front[1]) > max(0.012, self.front[1] * 0.1):
            self.history.clear()
            self.still = 0
            self.section = None
            raise NotReady(
                "正面と高さが違います。上下を変えず、同じ物の側面を映してください"
            )
        angle = abs(self.turn.angle)
        changed_width = abs(side[0] - self.front[0]) > max(0.009, 0.10 * self.front[0])
        self.changed = 72 <= angle <= 108 or (
            changed_width and (self.turn.tracked < 5 or angle < 8)
        )
        if self.changed and self.still >= 7:
            self.advance()
        return self.result
