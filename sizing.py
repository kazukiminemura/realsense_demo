"""Measure a single rectangular carton on a calibrated plane. Geometry in meters."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

MARGIN = 42
STABLE_FRAMES = 10


class NotReady(ValueError):
    """An actionable measurement status."""


@dataclass
class Box:
    dimensions: np.ndarray
    outline: np.ndarray


class StableMeter:
    def __init__(self, matrix, shape=(480, 640)):
        self.matrix = matrix
        y, x = np.indices(shape, dtype=np.float32)
        self.rays = np.stack(
            (
                (x - matrix[0, 2]) / matrix[0, 0],
                (y - matrix[1, 2]) / matrix[1, 1],
                np.ones_like(x),
            ),
            axis=-1,
        ).astype("f")
        self.area = np.zeros(shape, bool)
        self.area[MARGIN:-MARGIN, MARGIN:-MARGIN] = True
        self.history = deque(maxlen=STABLE_FRAMES)

    def update(self, depth):
        try:
            box = self.detect(depth)
        except NotReady:
            self.history.clear()
            raise
        if self.history:
            reference = self.history[0]
            if (
                np.max(np.abs(reference.dimensions - box.dimensions)) > 0.005
                or np.linalg.norm(
                    reference.outline.mean(axis=0) - box.outline.mean(axis=0)
                )
                > self.motion_limit
            ):
                self.history.clear()
        self.history.append(box)
        if len(self.history) == STABLE_FRAMES:
            return Box(
                np.median([b.dimensions for b in self.history], axis=0), box.outline
            )
        return None


class Meter(StableMeter):
    motion_limit = 5
    plane = None
    empty_frames = 0

    def calibrate(self, frames):
        self.history.clear()
        self.plane = None
        depth = np.median(frames, axis=0)
        mask = self.area & (depth > 0.35) & (depth < 1.6)
        if mask.sum() < self.area.sum() * 0.65:
            raise NotReady("台が十分に映っていません。距離と向きを調整してください")
        # Deterministic RANSAC rejects outliers, then refit the plane by least squares.
        points = (self.rays[mask] * depth[mask, None])[::19]
        rng = np.random.default_rng(4)
        sample = points[rng.choice(len(points), min(2000, len(points)), replace=False)]
        a, b, c = points[rng.integers(len(points), size=(3, 90))]
        normals = np.cross(b - a, c - a)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        offsets = (normals * a).sum(axis=1)
        votes = (np.abs(sample @ normals.T - offsets) < 0.008).sum(axis=0)
        votes[np.abs(normals[:, 2]) < 0.9] = 0
        i = votes.argmax()
        if votes[i] < len(sample) * 0.80:
            raise NotReady("平らな台を真上から映し、枠内を空にしてください")
        inliers = points[np.abs(points @ normals[i] - offsets[i]) < 0.008]
        center = inliers.mean(axis=0)
        normal = np.linalg.svd(inliers - center, full_matrices=False)[2][-1]
        if normal[2] < 0:
            normal = -normal
        distance = float(normal @ center)
        if not 0.35 < distance < 1.6:
            raise NotReady("台までの距離を調整してください")
        u = np.cross([0.0, 1.0, 0.0], normal)
        u /= np.linalg.norm(u)
        self.axes = np.stack((u, np.cross(normal, u))).astype("f")
        self.plane = (normal, distance)
        self.background = mask & (np.abs(distance - self.rays @ normal * depth) < 0.012)

    def detect(self, depth):
        previous_empty = self.empty_frames
        self.empty_frames = 0
        if self.plane is None:
            raise NotReady("空の台を登録してください")
        normal, distance = self.plane
        height = distance - (self.rays @ normal) * depth
        valid = self.area & (depth > 0.2)
        table = valid & self.background & (np.abs(height) < 0.012)
        if table.sum() < self.area.sum() * 0.18:
            raise NotReady("台が見えません。箱を外して台の登録を確認してください")
        if abs(np.median(height[table])) > 0.005:
            raise NotReady("台の位置が変わりました。箱を外して台を再登録してください")
        mask = cv2.medianBlur((valid & (height > 0.018)).astype("uint8"), 5)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        items = [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= 650]
        if not items:
            self.empty_frames = previous_empty + 1
            raise NotReady("枠の中に箱を置いてください")
        if len(items) > 1:
            raise NotReady("箱は1つだけ置いて、手を離してください")
        j = items[0]
        x, y, w, h, _ = stats[j]
        rows, cols = depth.shape
        if min(x, y, cols - x - w, rows - y - h) <= MARGIN + 3:
            raise NotReady("箱全体が枠内に収まるように移動してください")
        obj = (labels == j) & valid
        self.photo_mask = labels == j
        if self.background[obj].mean() < 0.92:
            raise NotReady("箱の下の台を確認できません。位置を変えてください")
        # Use the dominant height of the top face, excluding visible side walls.
        values = height[obj]
        bins = np.bincount(np.maximum(0, np.rint(values * 1000).astype(int)))
        peak = np.convolve(bins, np.ones(13), mode="same").argmax() / 1000
        top = obj & (np.abs(height - peak) < 0.009)
        if top.sum() < obj.sum() * 0.53 or (values > peak + 0.018).mean() > 0.035:
            raise NotReady("上面が平らな箱を置いて、手を離してください")
        z = float(np.median(height[top]))
        if z < 0.025:
            raise NotReady("高さが不足しています。2.5 cm以上の箱を使ってください")
        rays = self.rays[top]
        xyz = rays * ((distance - z) / (rays @ normal))[:, None]
        uv = (xyz @ self.axes.T).astype("f")
        rectangle = cv2.minAreaRect(uv)
        corners = cv2.boxPoints(rectangle)
        edges = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(edges[:2], axis=1)
        if lengths.min() < 0.03:
            raise NotReady("箱が小さすぎます")
        basis = edges[:2] / lengths[:, None]
        local = uv @ basis.T
        low, high = np.percentile(local, [0.1, 99.9], axis=0)
        spans = high - low
        if spans.min() <= 0:
            raise NotReady("上面が見えません")
        grid = np.clip(((local - low) / spans * 20).astype(int), 0, 19)
        coverage = np.unique(grid[:, 0] + 20 * grid[:, 1]).size / 400
        if coverage < 0.90:
            raise NotReady("上面の欠けが多いため採寸できません")
        # Convert the fitted outline back to pixels for visual inspection.
        outline_uv = (low + np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * spans) @ basis
        world = outline_uv @ self.axes + (distance - z) * normal
        pixel = world @ self.matrix.T
        outline = np.rint(pixel[:, :2] / pixel[:, 2:]).astype("int32")
        return Box(np.array([max(spans), min(spans), z]), outline)
