"""Measure visible extents of irregular objects without a support plane."""

import cv2
import numpy as np

from free_meter import BackgroundMeter
from segmentation import segment
from sizing import Box, MARGIN, NotReady
from turn_tracker import TurnTracker


class ObjectMeter(BackgroundMeter):
    def reset(self):
        super().reset()
        self.crop = None
        self.section = None
        self.front_mask = None
        self.side_mask = None
        self.frame = None
        self.shared = (1, 1)
        self.turn = TurnTracker()
        self.still = 0
        self.changed = False
        self.side_candidate = None
        self.height_warning = ""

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
        self.side_candidate = None
        self.height_warning = ""
        self.still = 0

    def detect(self, depth):
        fg = self.foreground(depth)
        if self.frame is not None:
            fg |= (
                self.area
                & (depth > 0.22)
                & (depth < 1.8)
                & (self.background - depth > 0.04)
            )
        h, w = depth.shape
        x1, y1, x2, y2 = self.crop or (MARGIN, MARGIN, w - MARGIN, h - MARGIN)
        mask = fg[y1:y2, x1:x2]
        z = depth[y1:y2, x1:x2]
        rgb = self.frame[y1:y2, x1:x2] if self.frame is not None else None
        region, clean = segment(
            rgb,
            z,
            mask,
            0.4 if self.front is not None else 0.32,
            guided=self.crop is not None,
        )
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
        # Keep estimated edge pixels out of tracking and the minimum sample count.
        measured = valid | ((region != 0) & (z == 0) & (clean > 0))
        surface = np.where(valid, z, clean)[measured]
        points = self.rays[y1:y2, x1:x2, :2][measured] * surface[:, None]
        # Level a tilted rectangular face without changing the axes of irregular items.
        if rgb is not None:
            center, (rw, rh), angle = cv2.minAreaRect(outline)
            roll = (angle + 45) % 90 - 45
            if 1.5 < abs(roll) < 25 and cv2.contourArea(outline) > 0.86 * rw * rh:
                theta = np.radians(roll)
                c, s = np.cos(theta), np.sin(theta)
                points = points @ np.array([[c, -s], [s, c]], dtype="f")
        # A paw or ear tip occupies far fewer pixels than a flat box edge.
        hull_area = cv2.contourArea(cv2.convexHull(outline))
        trim = (
            0.03
            if rgb is not None and cv2.contourArea(outline) < 0.9 * hull_area
            else 0.15
        )
        low, high = np.percentile(points, [trim, 100 - trim], axis=0)
        spans = high - low
        if min(spans) < 0.01:
            raise NotReady("輪郭を検出できません。角度を変えてください")
        self.mask = np.zeros(depth.shape, "uint8")
        self.mask[y1:y2, x1:x2] = valid
        self.product_mask = np.zeros_like(self.mask)
        self.product_mask[y1:y2, x1:x2] = region
        self.bounds = (low, spans)
        self.points = points
        self.surface = surface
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
        if self.front is not None and self.section is None:
            if self.height_warning or self.side_candidate is None:
                return
            self.section = self.side_candidate
        if self.section is not None and self.front is None:
            self.front_mask = self.silhouette()
            self.front = self.section.dimensions
            self.section = None
            self.phase = "側面"
            self.select((0, 0), (0, 0))
        elif self.section is not None and self.front is not None:
            self.side_mask = self.silhouette()
            side = self.section.dimensions
            front_axis, side_axis = self.shared
            if side_axis == 0:
                self.side_mask = np.rot90(self.side_mask)
            dims = np.array([self.front[0], side[1 - side_axis], self.front[1]])
            dims[2 if front_axis else 0] = max(self.front[front_axis], side[side_axis])
            self.result = Box(
                dims,
                self.section.outline,
            )

    def observe_side(self, depth, rgb):
        """Keep a current manual candidate even when automatic tracking is uncertain."""
        self.side_candidate = None
        self.height_warning = ""
        self.changed = False
        current = self.detect(depth)
        self.turn.observe(rgb, depth, self.rays, self.mask)
        self.side_candidate = current
        # Both views share one physical edge, even after a change of grip.
        axes = [(1, 1), (0, 1), (1, 0), (0, 0)]

        def error(pair):
            i, j = pair
            return abs(self.front[i] - current.dimensions[j]) / max(
                0.012, 0.1 * self.front[i]
            )

        match = min(axes, key=error)
        if error(match) > 1:
            self.height_warning = (
                f"正面 {self.front[0] * 100:.1f} × {self.front[1] * 100:.1f} cm。"
                "同じ辺が見えるように物だけを囲んでください。"
            )
            raise NotReady(self.height_warning)
        if match != self.shared and error(self.shared) > min(1, error(match) + 0.25):
            self.shared = match
            self.history.clear()
        return self.stabilize(current)

    def stabilize(self, current):
        self.history.append(current)
        if len(self.history) < 8 or self.turn.moving:
            return None
        # Compare to a rolling median rather than restarting on one noisy edge.
        recent = list(self.history)[-8:]
        dims = np.array([b.dimensions for b in recent])
        centers = np.array([cv2.boundingRect(b.outline) for b in recent], dtype=float)
        centers = centers[:, :2] + centers[:, 2:] / 2
        median = np.median(dims, axis=0)
        pixel = np.median(self.surface) / self.matrix[0, 0]
        if (
            np.max(np.abs(np.median(dims[-4:], axis=0) - np.median(dims[:4], axis=0)))
            > 0.005 + pixel
        ):
            return None
        near = (
            np.abs(dims - median) <= np.clip(median * 0.04, 0.005 + pixel, 0.009)
        ).all(axis=1)
        near &= (
            np.linalg.norm(centers - np.median(centers, axis=0), axis=1)
            <= self.motion_limit
        )
        if not near[-1] or near.sum() < 6:
            return None
        if self.front is not None:
            i, j = self.shared
            if abs(median[j] - self.front[i]) > max(0.012, 0.1 * self.front[i]):
                return None
        return Box(median, current.outline)

    def update(self, depth, rgb=None):
        if self.result is not None:
            return self.result
        self.frame = rgb
        self.section = None
        try:
            self.section = (
                self.stabilize(self.detect(depth))
                if self.front is None
                else self.observe_side(depth, rgb)
            )
        except NotReady:
            self.still = 0
            self.history.clear()
            self.turn.previous = None
            raise
        self.still = (
            self.still + 1 if self.section is not None and not self.turn.moving else 0
        )
        if self.section is None:
            return None
        if self.front is None:
            if self.still >= 4:
                self.advance()
            return None
        side = self.section.dimensions
        angle = abs(self.turn.angle)
        i, j = self.shared
        changed_width = abs(side[1 - j] - self.front[1 - i]) > max(
            0.009, 0.10 * self.front[1 - i]
        )
        self.changed = 72 <= angle <= 108 or (
            changed_width and (self.turn.tracked < 5 or angle < 8)
        )
        if self.changed and self.still >= 4:
            self.advance()
        return self.result
