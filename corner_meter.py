"""Measure the two visible vertical faces of an upright carton in one view."""

import numpy as np

from free_meter import BackgroundMeter
from sizing import Box, MARGIN, NotReady

GUIDE = "箱の縦の角を十字に合わせ、左右の面が同時に見えるようにしてください"


def fit_plane(points):
    # The two sides of the image are sampled separately to tolerate a gap at the seam.
    if len(points) < 500:
        raise NotReady(GUIDE)
    rng = np.random.default_rng(7)
    sample = points[rng.choice(len(points), size=min(1200, len(points)), replace=False)]
    a, b, c = sample[rng.integers(len(sample), size=(3, 64))]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    offsets = (a * n).sum(axis=1)
    votes = (np.abs(sample @ n.T - offsets) < 0.005).sum(axis=0)
    votes[(np.abs(n[:, 1]) > 0.3) | (np.abs(n[:, 2]) < 0.32)] = 0
    i = votes.argmax()
    if votes[i] < 0.32 * len(sample):
        raise NotReady(GUIDE)
    normal, offset = n[i], offsets[i]
    for _ in range(2):
        face = points[np.abs(points @ normal - offset) < 0.006]
        if len(face) < 400:
            raise NotReady(GUIDE)
        center = face.mean(axis=0)
        _, _, axes = np.linalg.svd(face - center, full_matrices=False)
        normal = axes[-1]
        if normal[2] < 0:
            normal = -normal
        offset = normal @ center
    return normal, offset


class CornerMeter(BackgroundMeter):
    def reset(self):
        super().reset()
        self.phase = "斜め持ち"

    def detect(self, depth):
        fg = self.foreground(depth)
        h, w = depth.shape
        mid = w // 2
        nearby = depth[h // 2 - 35 : h // 2 + 35, mid - 42 : mid + 42]
        local = nearby[fg[h // 2 - 35 : h // 2 + 35, mid - 42 : mid + 42]]
        if len(local) < 500:
            raise NotReady(GUIDE)
        z = np.percentile(local, 8)
        y, x = np.nonzero(fg & (depth > z - 0.08) & (depth < z + 0.48))
        rays = self.rays[y, x]
        points = rays * depth[y, x, None]
        n1, d1 = fit_plane(points[x < mid - 6])
        n2, d2 = fit_plane(points[x > mid + 6])
        if abs(n1 @ n2) > 0.10 or n1[0] < 0.32 or n2[0] > -0.32:
            raise NotReady(GUIDE)
        vertical = np.cross(n2, n1)
        vertical /= np.linalg.norm(vertical)
        if vertical[1] < 0:
            vertical = -vertical
        if vertical[1] < 0.96:
            raise NotReady("箱の角を縦にして持ってください")
        origin = np.linalg.solve(np.stack((n1, n2, vertical)), [d1, d2, 0.0])
        if not 0.2 < origin[2] < 1.8:
            raise NotReady(GUIDE)
        sides = []
        limits = []
        for normal, dist, sign in [(n1, d1, -1), (n2, d2, 1)]:
            along = sign * np.cross(vertical, normal)
            keep = (np.abs(points @ normal - dist) < 0.006) & (
                (points - origin) @ along > 0.002
            )
            if keep.sum() < 600:
                raise NotReady(GUIDE)
            # Project depth samples onto the fitted face before measuring its extents.
            r = rays[keep]
            face = r * (dist / (r @ normal))[:, None] - origin
            s = face @ along
            v = face @ vertical
            length = np.percentile(s, 99.8)
            low, high = np.percentile(v, [0.4, 99.6])
            if length < 0.04 or high - low < 0.04 or np.percentile(s, 2) > 0.025:
                raise NotReady(GUIDE)
            u_bin = np.clip((s / length * 12).astype(int), 0, 11)
            v_bin = np.clip(((v - low) / (high - low) * 12).astype(int), 0, 11)
            counts = np.bincount(u_bin + 12 * v_bin, minlength=144)
            if (counts > len(s) / 720).mean() < 0.90:
                raise NotReady("両方の面の四隅を映し、手で角を隠さないでください")
            limits.append([low, high])
            sides.append(along * length)
        if np.max(np.abs(np.subtract(*limits))) > 0.012:
            raise NotReady("左右の面の高さが合いません。箱を裏から支えてください")
        low, high = np.mean(limits, axis=0)
        top = origin + vertical * low
        bottom = origin + vertical * high
        left, right = sides
        outline = np.stack(
            [top, top + left, bottom + left, bottom, bottom + right, top + right]
        )
        px = outline @ self.matrix.T
        xy = px[:, :2] / px[:, 2:]
        if np.any(xy < MARGIN + 4) or np.any(xy > [w - MARGIN - 4, h - MARGIN - 4]):
            raise NotReady("箱全体を白枠に収めてください")
        a, b = np.linalg.norm(sides, axis=1)
        return Box(
            np.array([max(a, b), min(a, b), high - low]), np.rint(xy).astype("int32")
        )

    def update(self, depth):
        if self.result is None:
            self.result = super().update(depth)
        return self.result
