import os
import tkinter as tk
from time import monotonic
from tkinter import messagebox

import cv2
import numpy as np

from capture import Camera
from scanner import Scan, TrackingError, center_distance, export

BG = "#0c131c"
PANEL = "#182432"
TEXT = "#edf4fa"
MUTED = "#a8b9cc"
MINT = "#64e2be"
GOLD = "#ffcb7b"


def photo(image, width, height):
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return tk.PhotoImage(
        data=f"P6\n{width} {height}\n255\n".encode() + resized.tobytes(), format="PPM"
    )


def project(xyz, colors, side, angles, zoom, w, h):
    image = np.full((h, w, 3), (12, 19, 28), "uint8")
    for x in range(w // 2 % 32, w, 32):
        image[::32, x] = (51, 70, 87)
    yaw, pitch = angles
    a, b, c, d = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    rotation = np.array([[a, 0, b], [b * d, c, -a * d], [-b * c, d, a * c]])
    points = xyz @ rotation.T
    xy = np.rint(points[:, :2] * (zoom * min(w, h) / side) + [w / 2, h / 2]).astype(int)
    visible = ((xy >= 0) & (xy < [w - 1, h - 1])).all(axis=1)
    z = points[visible, 2]
    order = np.argsort(z)[::-1]
    x, y = xy[visible][order].T
    dots = colors[visible][order]
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        image[y + dy, x + dx] = dots
    return image


class Studio:
    def __init__(self, root, camera):
        self.root, self.camera = root, camera
        root.title("RealSense  /  3D Scan")
        root.configure(bg=BG)
        self.width = min(
            560,
            (root.winfo_screenwidth() - 100) // 2,
            max(380, (root.winfo_screenheight() - 320) * 2 // 3),
        )
        self.height = self.width * 3 // 4
        self.scan = self.folder = self.cloud = None
        self.running = self.four = self.busy = False
        self.angles = np.zeros(2)
        self.zoom = 1.0
        self.side = tk.StringVar(value="80")
        self.plane = tk.BooleanVar()
        self.last = self.start = monotonic()
        self.frames = self.fps = 0
        self.layout()
        root.bind("<space>", self.toggle)
        root.bind("<Escape>", self.close)
        root.bind("q", self.close)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.tick()

    def layout(self):
        def row():
            bar = tk.Frame(self.root, bg=BG)
            bar.pack(fill="x", padx=18, pady=6)
            return bar

        def label(bar, text, color=TEXT, size=10, edge="left"):
            widget = tk.Label(
                bar, text=text, bg=BG, fg=color, font=("Yu Gothic UI", size, "bold")
            )
            widget.pack(side=edge)
            return widget

        def button(bar, text, command, primary=False):
            widget = tk.Button(
                bar,
                text=text,
                command=command,
                relief="flat",
                bd=0,
                font=("Yu Gothic UI", 11, "bold"),
                cursor="hand2",
                padx=14,
                pady=7,
                bg=MINT if primary else PANEL,
                fg=BG if primary else TEXT,
                disabledforeground="#718394",
                activebackground="#a2efd9",
                takefocus=False,
            )
            widget.pack(side="left", padx=(0, 8))
            return widget

        header = row()
        label(header, "3D SCAN", MINT, 17)
        label(header, "    /    " + self.camera.name, MUTED, 11)
        self.stats = label(header, "接続中", TEXT, 11, "right")
        tools = row()
        self.mode = button(tools, "4入力を見る", self.switch)
        label(tools, "   範囲の一辺（cm） ", MUTED)
        self.size = tk.OptionMenu(tools, self.side, "30", "50", "80", "120", "200")
        self.size.configure(
            bg=PANEL, fg=TEXT, bd=0, highlightthickness=0, font=("Segoe UI", 11)
        )
        self.size.pack(side="left")
        self.filter = tk.Checkbutton(
            tools,
            text="保存時に最大平面を除去",
            variable=self.plane,
            bg=BG,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=BG,
            activeforeground=MINT,
            font=("Yu Gothic UI", 10),
            takefocus=False,
        )
        self.filter.pack(side="right")
        self.canvas = tk.Canvas(
            row(),
            width=self.width * 2 + 12,
            height=self.height,
            highlightthickness=0,
            bg=BG,
        )
        self.canvas.pack()
        self.left = self.canvas.create_image(0, 0, anchor="nw")
        self.right = self.canvas.create_image(self.width + 12, 0, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Double-Button-1>", self.home)
        self.hints = row()
        self.distance = label(self.hints, "カメラ", MUTED)
        self.legend = label(
            self.hints,
            "3D  /  ドラッグで回転・ホイールで拡大・ダブルクリックで正面",
            MUTED,
            10,
            "right",
        )
        actions = row()
        self.go = button(actions, "スキャン開始", self.toggle, True)
        self.save = button(actions, "モデルを保存", self.write)
        self.open = button(actions, "保存先を開く", lambda: os.startfile(self.folder))
        self.reset = button(actions, "リセット", self.clear)
        self.counter = label(actions, "", MINT, 11, "right")
        self.status = label(row(), "", TEXT, 11)
        self.controls()
        self.notice("対象物を中央に合わせ、スキャン開始を押してください")

    def notice(self, text, color=TEXT):
        self.status.configure(text=text, fg=color)

    def controls(self):
        captured = self.scan is not None and self.scan.count > 0
        self.go.configure(
            text="一時停止" if self.running else "再開" if captured else "スキャン開始",
            state="disabled" if self.four else "normal",
        )
        self.size.configure(state="disabled" if self.scan or self.four else "normal")
        self.save.configure(
            state="normal"
            if captured and not self.running and not self.four
            else "disabled"
        )
        self.open.configure(state="normal" if self.folder else "disabled")
        self.reset.configure(
            state="normal" if self.scan and not self.four else "disabled"
        )
        self.mode.configure(
            text="3Dに戻る" if self.four else "4入力を見る",
            state="disabled" if self.running else "normal",
        )
        self.counter.configure(text=f"統合  {self.scan.count if captured else 0} 枚")

    def toggle(self, event=None):
        if self.four or self.busy:
            return "break"
        self.running = not self.running
        if self.running and not self.scan:
            self.scan = Scan(self.camera.matrix, (480, 640), int(self.side.get()) / 100)
        self.controls()
        self.notice(
            "対象物を固定し、カメラをゆっくり動かしてください"
            if self.running
            else "一時停止中"
        )
        return "break"

    def switch(self):
        self.four = not self.four
        self.controls()
        self.legend.configure(
            text=""
            if self.four
            else "3D  /  ドラッグで回転・ホイールで拡大・ダブルクリックで正面"
        )
        self.notice("カラー・深度・左右赤外線" if self.four else "3Dスキャンモード")

    def clear(self):
        if self.scan.count and not messagebox.askyesno(
            "リセット", "現在のスキャンを破棄しますか？ 保存済みのファイルは残ります。"
        ):
            return
        self.scan = self.cloud = None
        self.running = False
        self.home()
        self.controls()
        self.notice("対象物を中央に合わせてください")

    def write(self):
        self.busy = True
        self.notice("メッシュを生成しています…")
        self.root.update_idletasks()
        try:
            mesh = self.scan.mesh(self.plane.get())
            self.folder = export(mesh).resolve()
            self.notice(
                f"保存完了   /   {len(mesh.triangles):,} 面   /   scans/{self.folder.name}",
                MINT,
            )
            self.controls()
        except (ValueError, RuntimeError, OSError) as exc:
            self.notice(str(exc), GOLD)
        finally:
            self.busy = False
            self.last = monotonic()

    def press(self, e):
        self.anchor = (e.x, e.y) if e.x > self.width and not self.four else None

    def drag(self, e):
        if getattr(self, "anchor", None):
            self.angles += (np.array([e.x, e.y]) - self.anchor) * [0.01, -0.01]
            self.anchor = (e.x, e.y)
            self.redraw()

    def wheel(self, e):
        if e.x > self.width and not self.four:
            self.zoom = np.clip(self.zoom * 1.12 ** (e.delta / 120), 0.2, 8)
            self.redraw()

    def home(self, e=None):
        self.angles[:] = 0
        self.zoom = 1.0
        self.redraw()

    def redraw(self):
        if self.cloud is None or self.four:
            return
        img = project(
            *self.cloud,
            int(self.side.get()) / 100,
            self.angles,
            self.zoom,
            self.width,
            self.height,
        )
        self.point_image = photo(img, self.width, self.height)
        self.canvas.itemconfigure(self.right, image=self.point_image)

    def scan_frame(self, rgb, depth):
        distance = center_distance(depth)
        if self.running:
            try:
                if self.scan.add(rgb, depth):
                    self.cloud = self.scan.points()
                    self.controls()
                    self.redraw()
                self.notice(
                    "統合中   /   ゆっくり移動し、撮り終えたら一時停止してください",
                    MINT,
                )
            except TrackingError as exc:
                self.notice(str(exc), GOLD)
                if not self.scan.count:
                    self.running = False
                    self.scan = None
                    self.controls()
        if not self.scan:
            side = int(self.side.get()) / 100
            k = self.camera.matrix
            y, x = np.mgrid[:480:2, :640:2]
            z = depth[::2, ::2]
            xyz = np.stack(
                (
                    (x - k[0, 2]) * z / k[0, 0],
                    (y - k[1, 2]) * z / k[1, 1],
                    z - distance,
                ),
                axis=-1,
            )
            mask = (z > 0) & (np.abs(xyz) < side / 2).all(axis=2) & (distance > 0)
            self.cloud = xyz[mask], rgb[::2, ::2][mask]
            self.redraw()
        metric = f"{distance:.2f} m" if distance else "--"
        self.distance.configure(
            text=f"中央  {metric}    /    {'統合結果' if self.scan else '範囲プレビュー'}  {len(self.cloud[0]) if self.cloud else 0:,} 点"
        )
        cv2.drawMarker(rgb, (320, 240), (0, 0, 0), markerSize=24, thickness=4)
        cv2.drawMarker(rgb, (320, 240), (100, 226, 190), markerSize=24, thickness=2)
        self.live = photo(rgb, self.width, self.height)
        self.canvas.coords(self.left, 0, 0)
        self.canvas.itemconfigure(self.right, state="normal")

    def tick(self):
        try:
            data = self.camera.read(self.four, self.fps)
            if data is not None:
                self.last = monotonic()
                if self.four:
                    self.live = photo(
                        data[0], round(self.height * 1316 / 1112), self.height
                    )
                    self.canvas.coords(
                        self.left, self.width + 6 - self.live.width() // 2, 0
                    )
                    self.canvas.itemconfigure(self.right, state="hidden")
                    self.distance.configure(text="4入力   /   Q または Esc で終了")
                else:
                    self.scan_frame(*data)
                self.canvas.itemconfigure(self.left, image=self.live)
                self.frames += 1
                if self.last - self.start >= 1:
                    self.fps = self.frames / (self.last - self.start)
                    self.stats.configure(text=f"{self.fps:.1f} FPS")
                    self.frames, self.start = 0, self.last
            elif monotonic() - self.last > 5:
                raise RuntimeError("映像が届きません")
        except (RuntimeError, cv2.error) as exc:
            self.running = False
            self.controls()
            self.notice(f"取得停止。保存後に再起動してください   /   {exc}", GOLD)
            return
        self.root.after(5, self.tick)

    def close(self, event=None):
        if (
            self.scan
            and self.scan.count
            and not messagebox.askyesno(
                "終了", "スキャン画面を閉じますか？ 未保存のデータは失われます。"
            )
        ):
            return
        self.root.destroy()


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        camera = Camera()
    except RuntimeError as exc:
        messagebox.showerror(
            "RealSense", f"USB 3接続と他アプリのカメラ使用を確認してください。\n{exc}"
        )
        root.destroy()
        return
    try:
        Studio(root, camera)
        root.deiconify()
        root.mainloop()
    finally:
        camera.close()


if __name__ == "__main__":
    main()
