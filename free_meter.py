"""Two-view carton measurement using a fixed camera and a depth background."""

import cv2
import numpy as np

from sizing import Box, MARGIN, NotReady, StableMeter


class BackgroundMeter(StableMeter):
    motion_limit = 18
    background = None

    def __init__(self, matrix, shape=(480, 640)):
        super().__init__(matrix, shape)
        h, w = shape
        self.center = (slice(h // 2 - 14, h // 2 + 15), slice(w // 2 - 14, w // 2 + 15))
        self.reset()

    def reset(self):
        self.history.clear()
        self.front = None
        self.phase = "正面"
        self.clear_count = 0
        self.result = None

    def calibrate(self, frames):
        self.reset()
        self.background = None
        bg = np.median(frames, axis=0)
        if np.mean(bg[self.area] > 0.35) < 0.2:
            raise NotReady(
                "中央に背景が映るようにして再登録してください（背景は4 m以内）"
            )
        self.background = bg
        self.missing = np.mean(np.asarray(frames) == 0, axis=0) >= 0.9

    def foreground(self, depth):
        if self.background is None:
            raise NotReady("背景を登録してください")
        return (
            self.area
            & (depth > 0.22)
            & (depth < 1.8)
            & ((self.background - depth > 0.07) | self.missing)
        )


class FreeMeter(BackgroundMeter):
    def detect(self, depth):
        fg = self.foreground(depth)
        center = fg[self.center]
        if center.mean() < 0.65:
            raise NotReady(
                f"箱の{self.phase}を中央に合わせてください。背景から10 cm以上離します"
            )
        z = np.median(depth[self.center][center])
        seed = fg & (np.abs(depth - z) < 0.035)
        component = self.central_region(seed)
        # Fit the face, then refine it to separate the box from fingers and sleeves.
        xyz = self.rays * depth[..., None]
        for tolerance in (0.012, 0.007):
            sample = xyz[component][::6]
            mean = sample.mean(axis=0)
            normal = np.linalg.svd(sample - mean, full_matrices=False)[2][-1]
            if abs(normal[2]) < 0.975:
                raise NotReady("測る面をカメラと平行に向けてください")
            distance = float(normal @ mean)
            component = self.central_region(
                fg & (np.abs(xyz @ normal - distance) < tolerance)
            )
        y, x = np.nonzero(component)
        h, w = depth.shape
        if min(x.min(), y.min(), w - x.max() - 1, h - y.max() - 1) < MARGIN + 4:
            raise NotReady("箱が白枠からはみ出しています")
        known = component & ~self.missing
        if known.any() and (self.background[known] - depth[known]).mean() < 0.09:
            raise NotReady("箱を背景からもう少し離してください")
        # Measure the main rectangle in face coordinates, not the distance to the wall.
        u = np.cross([0.0, 1.0, 0.0], normal)
        u /= np.linalg.norm(u)
        axes = np.stack((u, np.cross(normal, u)))
        rays = self.rays[component]
        local = (rays * (distance / (rays @ normal))[:, None]) @ axes.T
        corners = cv2.boxPoints(cv2.minAreaRect(local.astype("f")))
        edges = np.diff(corners, axis=0)[:2]
        lengths = np.linalg.norm(edges, axis=1)
        if min(lengths) < 0.035:
            raise NotReady("測定面が小さすぎます")
        basis = edges / lengths[:, None]
        if abs(basis[0, 0]) < abs(basis[1, 0]):
            basis = basis[::-1]
        if abs(basis[0, 0]) < 0.94:
            raise NotReady("箱の下辺が水平になるように持ってください")
        coords = local @ basis.T
        low, high = np.percentile(coords, [0.15, 99.85], axis=0)
        spans = high - low
        if min(spans) < 0.03:
            raise NotReady("測定面が小さすぎます")
        grid = np.clip(((coords - low) / spans * 16).astype(int), 0, 15)
        counts = np.bincount(grid[:, 0] + 16 * grid[:, 1], minlength=256)
        if (counts > len(coords) / 1024).mean() < 0.93:
            raise NotReady("四隅まで見えるように箱を裏から支えてください")
        outline = (
            low + np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * spans
        ) @ basis @ axes + distance * normal
        pixels = outline @ self.matrix.T
        return Box(spans, np.rint(pixels[:, :2] / pixels[:, 2:]).astype("int32"))

    @staticmethod
    def central_region(mask):
        clean = cv2.medianBlur(mask.astype("uint8"), 5)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
        h, w = labels.shape
        j = labels[h // 2, w // 2]
        if not j or stats[j, cv2.CC_STAT_AREA] < 1200:
            raise NotReady("平らな面の中央を十字に合わせてください")
        return (labels == j) & mask

    def advance(self):
        if self.phase == "回転待ち":
            self.phase = "側面"

    def update(self, depth):
        if self.result is not None:
            return self.result
        if self.phase == "回転待ち":
            visible = depth[self.center]
            bg = self.background[self.center]
            clear = ((visible > 0) & (np.abs(visible - bg) < 0.04)).mean() > 0.5
            self.clear_count = self.clear_count + 1 if clear else 0
            if self.clear_count >= 5:
                self.advance()
            return None
        face = super().update(depth)
        if face is None:
            return None
        if self.front is None:
            self.front_outline = face.outline
            self.front = face.dimensions
            self.phase = "回転待ち"
            self.history.clear()
            return None
        if abs(self.front[1] - face.dimensions[1]) > max(0.008, self.front[1] * 0.05):
            self.history.clear()
            raise NotReady(
                "正面と高さが一致しません。上下を変えずに側面を向けてください"
            )
        a, b = self.front[0], face.dimensions[0]
        height = (self.front[1] + face.dimensions[1]) / 2
        self.result = Box(np.array([max(a, b), min(a, b), height]), face.outline)
        return self.result
