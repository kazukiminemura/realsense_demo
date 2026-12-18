"""Librealsense examples adapted for a single D415 and a shared Tk window."""

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from tkinter import messagebox

import cv2
import numpy as np
import pyrealsense2 as rs

from capture import Camera
from demo import depth_view, render
from grabcuts import comparison, remove_background
from preview_utils import photo, project
from sdk_detector import detect, load_detector
from sdk_sensors import Latency, Motion

NAMES = (
    "4画面",
    "位置合わせ",
    "背景除去",
    "2点間測定",
    "3D点群",
    "深度補正",
    "輪郭補正",
    "Motion",
    "OpenVINO",
    "Latency",
)
BG, PANEL, MINT = "#0c131c", "#1a2938", "#6de5c1"


def distance_cm(intrinsics, meters, pair):
    points = [
        rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], float(meters[y, x]))
        for x, y in pair
    ]
    return 100 * np.linalg.norm(np.subtract(*points))


def point_view(points, color, angles, zoom):
    xyz = np.asarray(points.get_vertices()).view("f").reshape(-1, 3)
    uv = np.asarray(points.get_texture_coordinates()).view("f").reshape(-1, 2)
    h, w = color.shape[:2]
    pixels = np.rint(uv * [w, h]).astype(int)
    ok = (
        (xyz[:, 2] > 0)
        & (xyz[:, 2] < 4)
        & ((pixels >= 0) & (pixels < [w, h])).all(axis=1)
    )
    idx = np.flatnonzero(ok)[::2]
    if not idx.size:
        return np.zeros_like(color)
    x, y = pixels[idx].T
    z = np.median(xyz[idx, 2])
    return project(xyz[idx] - [0, 0, z], color[y, x], z, angles, zoom, w, h)


class Examples:
    def __init__(self, camera):
        self.camera = camera
        self.align = [camera.align, rs.align(rs.stream.depth)]
        self.pc = rs.pointcloud()
        self.loader = ThreadPoolExecutor(max_workers=1)
        self.model = self.motion = None
        self.select(0)

    def close(self):
        if self.motion:
            self.motion.close()
        self.loader.shutdown(wait=False)

    def select(self, mode):
        if self.motion:
            self.motion.close()
            self.motion = None
        self.mode = mode
        self.reverse = False
        self.limit = 1.0
        self.pair = []
        self.frozen = None
        self.angles = np.zeros(2)
        self.zoom = 1.0
        self.count = 4
        if mode == 7:
            self.motion = Motion()
            self.motion.start(self.camera.pipeline.get_active_profile().get_device())
        elif mode == 8:
            self.threshold = 0.4
            if self.model is None or (self.model.done() and self.model.exception()):
                self.model = self.loader.submit(load_detector)
        elif mode == 9:
            self.latency = Latency()
        if mode == 5:
            self.filters = (
                rs.decimation_filter(),
                rs.disparity_transform(True),
                rs.spatial_filter(),
                rs.temporal_filter(),
                rs.disparity_transform(False),
                rs.hole_filling_filter(),
            )

    def adjust(self, steps):
        if self.mode == 1:
            self.reverse = not self.reverse
        elif self.mode in (2, 6):
            self.limit = np.clip(self.limit + steps * 0.1, 0.2, 4)
        elif self.mode == 4:
            self.zoom = np.clip(self.zoom * 1.12**steps, 0.2, 6)
        elif self.mode == 5:
            self.count = int(np.clip(self.count + steps, 1, 4))
        elif self.mode == 8:
            self.threshold = float(np.clip(self.threshold + steps * 0.05, 0.1, 0.95))

    def measure(self, color, depth):
        if not self.pair:
            self.frozen = color.copy()
            self.meters = np.asarray(depth.get_data()).astype("f") * depth.get_units()
            self.intrinsics = depth.profile.as_video_stream_profile().intrinsics
        image = self.frozen.copy()
        hint = "始点をクリックして静止　／　右クリックで撮り直し"
        if self.pair:
            hint = "終点をクリック　／　右クリックで撮り直し"
        if len(self.pair) == 2:
            cv2.line(image, *self.pair, (50, 235, 190), 2)
            length = distance_cm(self.intrinsics, self.meters, self.pair)
            hint = f"直線距離　{length:.1f} cm　／　右クリックで撮り直し"
        for point in self.pair:
            cv2.circle(image, point, 6, (0, 0, 0), -1)
            cv2.circle(image, point, 4, (50, 235, 190), -1)
        return image, hint

    def draw(self, frames, fps):
        if self.mode == 0:
            return render(
                frames, self.camera.name, fps
            ), "カラー・深度・左赤外線・右赤外線"
        if self.mode in (1, 2, 3, 6):
            frames = self.align[self.reverse].process(frames)
        depth = frames.get_depth_frame()
        rgb = frames.get_color_frame()
        color = np.asarray(rgb.get_data())
        if self.mode == 7:
            return self.motion.draw(color, self.camera.name)
        if self.mode == 8:
            if not self.model.done():
                return color, "OpenVINO 準備中…　初回のみモデルを取得します（約20 MB）"
            if self.model.exception():
                return (
                    color,
                    f"右クリックで再試行　／　{str(self.model.exception())[:70]}",
                )
            image, count = detect(self.model.result(), color, self.threshold)
            return (
                image,
                f"OpenVINO CPU　検出 {count}件　／　信頼度 {self.threshold:.0%} 以上　ホイールで調整",
            )
        if self.mode == 9:
            return self.latency.draw(color)
        if self.mode == 1:
            heat, _ = depth_view(depth)
            mix = cv2.addWeighted(color, 0.55, heat, 0.45, 0)
            direction = "カラー → 深度" if self.reverse else "深度 → カラー"
            return mix, direction + "　／　クリックで基準を切り替え"
        if self.mode in (2, 6):
            meters = np.asarray(depth.get_data()).astype("f") * depth.get_units()
            if self.mode == 6:
                self.meters = meters
                return comparison(color, meters, self.limit), (
                    f"左　深度のみ　／　右　GrabCut　　{self.limit:.2f} m　　物をクリック・ホイールで調整"
                )
            return remove_background(
                color, meters, self.limit
            ), f"{self.limit:.1f} m まで表示　／　ホイールで距離を調整"
        if self.mode == 3:
            return self.measure(color, depth)
        if self.mode == 4:
            self.pc.map_to(rgb)
            image = point_view(self.pc.calculate(depth), color, self.angles, self.zoom)
            return (
                image,
                "ドラッグで回転　／　ホイールで拡大・縮小　／　右クリックでリセット",
            )
        filtered = depth
        # Apply disparity transforms as a pair around the smoothing filters.
        for i, filt in enumerate(self.filters):
            if (1, 2, 2, 3, 2, 4)[i] <= self.count:
                filtered = filt.process(filtered)
        before, _ = depth_view(depth)
        view, _ = depth_view(filtered.as_depth_frame())
        label = ("間引き", "空間補正", "時間補正", "穴埋め")[self.count - 1]
        return np.hstack(
            (before, cv2.resize(view, (640, 480), interpolation=cv2.INTER_NEAREST))
        ), f"左　元の深度　／　右　{label}まで適用　／　ホイールで段階を変更"


class Viewer:
    def __init__(self, root, camera):
        self.root = root
        self.examples = Examples(camera)
        root.title("RealSense  /  SDK デモ")
        root.configure(bg=BG)
        root.geometry(
            f"{min(1050, root.winfo_screenwidth() - 50)}x{min(760, root.winfo_screenheight() - 95)}"
        )
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=14, pady=12)
        self.tabs = []
        for i, name in enumerate(NAMES):
            b = tk.Button(
                bar,
                text=f"{(i + 1) % 10}  {name}",
                borderwidth=0,
                pady=9,
                font=("Yu Gothic UI", 11, "bold"),
                activebackground=MINT,
                command=lambda i=i: self.switch(i),
            )
            bar.columnconfigure(i % 5, weight=1, uniform="tabs")
            b.grid(row=i // 5, column=i % 5, sticky="ew", padx=2, pady=2)
            root.bind(str((i + 1) % 10), lambda e, i=i: self.switch(i))
            self.tabs.append(b)
        self.hint = tk.Label(
            root, bg=PANEL, fg=MINT, font=("Yu Gothic UI", 13, "bold"), pady=10
        )
        self.hint.pack(side="bottom", fill="x")
        self.screen = tk.Label(root, bg=BG, bd=0)
        self.screen.pack(expand=True, fill="both")
        self.screen.bind("<Button-1>", self.click)
        self.screen.bind("<Button-3>", lambda e: self.switch(self.examples.mode))
        self.screen.bind("<B1-Motion>", self.drag)
        self.screen.bind(
            "<MouseWheel>", lambda e: self.examples.adjust(int(e.delta / 120))
        )
        for key, step in (("<Left>", -1), ("<Right>", 1)):
            root.bind(key, lambda e, s=step: self.examples.adjust(s))
        root.bind("<Escape>", lambda e: root.destroy())
        root.bind("q", lambda e: root.destroy())
        self.switch(0)
        self.last = self.start = monotonic()
        self.fps = self.frames = 0
        root.after(30, self.tick)

    def switch(self, i):
        self.examples.select(i)
        self.anchor = None
        self.invalid_until = 0
        self.screen.configure(image="")
        self.hint.configure(text="映像を取得中…")
        for j, b in enumerate(self.tabs):
            b.configure(bg=MINT if i == j else PANEL, fg=BG if i == j else "white")

    def click(self, e):
        m = self.examples
        if m.mode == 1:
            m.adjust(1)
        elif m.mode == 4:
            self.anchor = np.array([e.x, e.y])
        elif (m.mode == 3 and m.frozen is not None and len(m.pair) < 2) or (
            m.mode == 6 and self.screen.cget("image")
        ):
            w, h = self.image.width(), self.image.height()
            width = 1280 if m.mode == 6 else 640
            x = (e.x - (self.screen.winfo_width() - w) // 2) * width // w
            y = (e.y - (self.screen.winfo_height() - h) // 2) * 480 // h
            if 0 <= x < width and 0 <= y < 480:
                x %= 640
                if m.meters[y, x] > 0:
                    if m.mode == 6:
                        m.limit = np.clip(float(m.meters[y, x]) + 0.15, 0.2, 4)
                    else:
                        m.pair.append((x, y))
                    self.invalid_until = 0
                else:
                    self.invalid_until = monotonic() + 1.5

    def drag(self, e):
        if self.anchor is not None:
            pos = np.array([e.x, e.y])
            self.examples.angles += (pos - self.anchor) * [0.01, -0.01]
            self.anchor = pos

    def tick(self):
        try:
            frames = self.examples.camera.pipeline.poll_for_frames()
            now = monotonic()
            if frames and frames.get_depth_frame() and frames.get_color_frame():
                image, hint = self.examples.draw(frames, self.fps)
                if image is not None:
                    self.last = now
                    self.frames += 1
                    if now - self.start >= 1:
                        self.fps = self.frames / (now - self.start)
                        self.frames, self.start = 0, now
                    h, w = image.shape[:2]
                    ratio = min(
                        self.screen.winfo_width() / w, self.screen.winfo_height() / h
                    )
                    self.image = photo(
                        image[:, :, ::-1],
                        max(1, int(w * ratio)),
                        max(1, int(h * ratio)),
                    )
                    self.screen.configure(image=self.image)
                    if self.examples.mode == 9:
                        hint += self.examples.latency.displayed(
                            frames.get_color_frame()
                        )
                    self.hint.configure(
                        text="深度がありません。近くの点を選んでください"
                        if now < self.invalid_until
                        else hint
                    )
            if now - self.last > 5:
                raise RuntimeError("映像が届きません。USB接続を確認してください。")
        except (RuntimeError, cv2.error) as exc:
            messagebox.showerror("RealSense", str(exc))
            self.root.destroy()
            return
        self.root.after(8, self.tick)


def main(initial=0):
    root = tk.Tk()
    root.withdraw()
    try:
        camera = Camera()
    except RuntimeError as exc:
        messagebox.showerror(
            "RealSense",
            "他のカメラアプリを閉じ、USB接続を確認してください。\n" + str(exc),
        )
        root.destroy()
        return
    try:
        viewer = Viewer(root, camera)
        try:
            viewer.switch(initial)
            root.deiconify()
            root.mainloop()
        finally:
            viewer.examples.close()
    finally:
        camera.close()


if __name__ == "__main__":
    main()
