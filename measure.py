"""Desktop interface for RealSense object measurements."""

import csv
import os
import tkinter as tk
from datetime import datetime
from pathlib import Path
from time import monotonic
from tkinter import messagebox

import cv2

from capture import Camera
from corner_meter import CornerMeter
from free_meter import BackgroundMeter, FreeMeter
from object_meter import ObjectMeter
from object_model import preview, reconstruct, save_model
from sizing import MARGIN, Meter, NotReady


BG = "#f1f5f7"
FG = "#182c3c"
MUTED = "#536779"
MINT = "#007665"
LOG = Path("measurements/boxes.csv")
LIMITS = (60, 80, 100, 120, 140, 160, 180, 200)


def values(dimensions):
    cm = dimensions * 100
    total = cm.sum()
    band = next((str(n) for n in LIMITS if total <= n), "200超")
    if any(abs(total - limit) <= 1 for limit in LIMITS):
        band = "要確認"
    return [*(f"{v:.1f}" for v in cm), f"{total:.1f}", band]


def append_csv(path, dimensions):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(
                ["日時", "幅_cm", "奥行き_cm", "高さ_cm", "3辺合計_cm", "サイズ目安"]
            )
        writer.writerow(
            [datetime.now().isoformat(timespec="seconds"), *values(dimensions)]
        )


class MeasureApp:
    MODES = {
        ObjectMeter: "一般物",
        CornerMeter: "箱を斜めに測る",
        FreeMeter: "箱を2面で測る",
        Meter: "台に置いて測る",
    }

    def __init__(self, root, camera):
        self.root, self.camera = root, camera
        root.title("RealSense  /  自動採寸")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.meter = ObjectMeter(camera.matrix)
        self.online = True
        self.control_state = None
        self.last = monotonic()
        self.samples = None
        self.model = self.result = self.drag_start = None
        self.folder = LOG.parent
        self.build()
        for key, action in {
            "c": self.register,
            "r": self.reset,
            "s": self.save,
            "n": self.advance,
            "f": self.switch,
            "t": lambda: self.begin(Meter),
            "g": lambda: self.begin(ObjectMeter),
            "<Escape>": root.destroy,
        }.items():
            root.bind(key, lambda e, fn=action: fn())
        self.guide(0, "背景を準備しています", "物と手を枠の外に出してください。")
        initial = self.meter
        root.after(
            2000,
            lambda: self.register() if self.meter is initial and self.online else None,
        )
        self.tick()

    def build(self):
        def label(parent, title, size=16, color=FG, bold=False, **kw):
            return tk.Label(
                parent,
                text=title,
                bg=parent["bg"],
                fg=color,
                font=("Yu Gothic UI", -size, "bold" if bold else "normal"),
                bd=0,
                **kw,
            )

        def button(parent, title, action, primary=False):
            return tk.Button(
                parent,
                text=title,
                command=action,
                font=("Yu Gothic UI", -15, "bold"),
                bg=MINT if primary else "#e4eaf0",
                fg="white" if primary else FG,
                activebackground="#0a6359" if primary else "#d1dee7",
                activeforeground="white" if primary else FG,
                relief="flat",
                bd=0,
                cursor="hand2",
                padx=16,
                pady=9,
            )

        head = tk.Frame(self.root, bg=BG)
        head.pack(fill="x", padx=20, pady=12)
        label(head, "自動採寸", 24, FG, True).pack(side="left")
        label(head, "   /   " + self.camera.name, 15, MUTED).pack(side="left")
        self.mode = tk.Menubutton(
            head,
            text="一般物  ▾",
            font=("Yu Gothic UI", -15, "bold"),
            bg="white",
            fg=FG,
            activebackground="#ddf4ed",
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        )
        menu = tk.Menu(self.mode, tearoff=False, font=("Yu Gothic UI", -15))
        for kind, name in self.MODES.items():
            menu.add_command(label=name, command=lambda k=kind: self.begin(k))
        self.mode.config(menu=menu)
        self.mode.pack(side="right")
        label(head, "測定方法   ", 14, MUTED).pack(side="right")
        main = tk.Frame(self.root, bg=BG)
        main.pack(padx=20)
        self.view = tk.Label(main, bg="#0c1623", bd=0)
        self.view.grid(row=0, column=0)
        self.view.config(image=self.blank())
        self.view.bind("<ButtonPress-1>", self.start_crop)
        self.view.bind("<B1-Motion>", self.move_crop)
        self.view.bind("<ButtonRelease-1>", self.end_crop)
        panel = tk.Frame(main, bg="white", width=338, height=480)
        panel.grid(row=0, column=1, padx=(16, 0))
        panel.pack_propagate(False)
        progress = tk.Frame(panel, bg="white")
        progress.pack(fill="x", padx=22, pady=(23, 15))
        self.steps = []
        for i in range(3):
            part = tk.Frame(progress, bg="white")
            part.pack(side="left", expand=True, fill="x", padx=2)
            bar = tk.Frame(part, height=4)
            bar.pack(fill="x")
            name = label(part, "", 14, MUTED, True)
            name.pack(pady=(6, 0))
            self.steps.append((bar, name))
        self.badge = label(panel, "", 22, FG, True, anchor="w")
        self.badge.pack(fill="x", padx=22)
        self.status = label(
            panel, "", 16, MUTED, wraplength=292, justify="left", anchor="nw", height=3
        )
        self.status.pack(fill="x", padx=22, pady=(6, 4))
        self.outputs = []
        for i, name in enumerate(("幅", "奥行き", "高さ", "3辺合計", "サイズ目安")):
            if i in (0, 3):
                tk.Frame(panel, bg="#e5ebef", height=1).pack(fill="x", padx=22, pady=6)
            row = tk.Frame(panel, bg="white")
            row.pack(fill="x", padx=22, pady=3)
            label(row, name, 16, MUTED, i == 3).pack(side="left")
            if i < 4:
                label(row, "  cm", 14, MUTED).pack(side="right")
            val = label(row, "—", 26 if i < 4 else 19, MINT if i == 3 else FG, True)
            val.pack(side="right")
            self.outputs.append(val)

        actions = tk.Frame(self.root, bg=BG, height=48)
        actions.pack(fill="x", padx=20, pady=14)
        actions.pack_propagate(False)
        self.calibrate = button(actions, "背景を撮り直す", self.register)
        self.calibrate.pack(side="left")
        self.reset_button = button(actions, "やり直す", self.reset)
        self.reset_button.pack(side="left", padx=10)
        self.note = label(actions, "", 14, MUTED)
        self.note.pack(side="left")
        self.next_button = button(actions, "手動で確定", self.advance)
        self.save_button = button(actions, "CSVに保存", self.save)
        self.open_button = button(
            actions, "保存先を開く", lambda: os.startfile(self.folder.resolve())
        )
        self.again = button(actions, "次を測る", self.reset, True)

    def blank(self):
        self.image = tk.PhotoImage(width=640, height=480)
        return self.image

    def guide(self, step, title, detail):
        names = (
            ("正面", "側面", "結果")
            if isinstance(self.meter, (ObjectMeter, FreeMeter))
            else ("準備", "測定", "結果")
        )
        for i, (bar, name) in enumerate(self.steps):
            bar.config(bg=MINT if i <= step else "#e5ebef")
            name.config(text=f"{i + 1}  {names[i]}", fg=MINT if i == step else MUTED)
        self.badge.config(text=title)
        self.status.config(text=detail)

    def controls(self, done=False, manual=None):
        if not self.online:
            return
        handheld = isinstance(self.meter, BackgroundMeter)
        can_reset = handheld and self.meter.background is not None
        can_open = done and self.folder.exists()
        state = (done, manual, can_reset, can_open)
        if self.control_state == state:
            return
        self.control_state = state
        for widget in (
            self.next_button,
            self.save_button,
            self.again,
            self.open_button,
            self.reset_button,
        ):
            if widget.winfo_manager():
                widget.pack_forget()
        if done:
            if handheld:
                self.again.pack(side="right")
            if can_open:
                self.open_button.pack(side="right", padx=8)
            self.save_button.pack(side="right")
        else:
            if can_reset:
                self.reset_button.pack(side="left", padx=10, before=self.note)
            if manual:
                self.next_button.config(text=manual)
                self.next_button.pack(side="right")

    def start_crop(self, e):
        if self.model is not None:
            self.rotation_start = e.x
        elif (
            isinstance(self.meter, ObjectMeter)
            and self.meter.background is not None
            and not self.result
        ):
            self.drag_start = self.drag_end = (e.x, e.y)

    def move_crop(self, e):
        if self.model is not None:
            self.yaw += (e.x - getattr(self, "rotation_start", e.x)) * 0.012
            self.rotation_start = e.x
            self.show(preview(self.model, self.yaw))
        elif self.drag_start:
            self.drag_end = (e.x, e.y)

    def end_crop(self, e):
        if self.drag_start:
            self.meter.select(self.drag_start, (e.x, e.y))
            self.drag_start = None

    def show(self, rgb):
        self.image = tk.PhotoImage(
            data=b"P6\n640 480\n255\n" + rgb.tobytes(), format="PPM"
        )
        self.view.config(image=self.image)

    def display(self, box=None):
        self.result = box
        data = values(box.dimensions) if box else ["—"] * 5
        for widget, value in zip(self.outputs, data):
            widget.config(text=value)

    def save(self):
        if not self.result:
            return
        try:
            path = (
                LOG.with_name("objects.csv")
                if isinstance(self.meter, ObjectMeter)
                else LOG
            )
            append_csv(path, self.result.dimensions)
            self.note.config(text=f"{path.name} に保存しました")
            self.controls(True)
        except OSError:
            messagebox.showerror(
                "保存エラー", "CSVを閉じて、もう一度保存してください。"
            )

    def reset(self):
        if not self.online or self.samples is not None:
            return
        if (
            isinstance(self.meter, BackgroundMeter)
            and self.meter.background is not None
        ):
            self.meter.reset()
            self.clear()

    def clear(self):
        self.model = self.drag_start = None
        self.folder = LOG.parent
        self.display()
        self.controls()
        self.note.config(text="")
        self.mode.config(text=self.MODES[type(self.meter)] + "  ▾")
        self.calibrate.config(
            text="台を撮り直す" if isinstance(self.meter, Meter) else "背景を撮り直す"
        )

    def register(self):
        self.begin(type(self.meter), force=True)

    def switch(self):
        self.begin(FreeMeter if isinstance(self.meter, CornerMeter) else CornerMeter)

    def begin(self, kind, force=False):
        if not self.online:
            return
        old = self.meter
        self.meter = kind(self.camera.matrix)
        self.samples = None
        if (
            not force
            and isinstance(old, BackgroundMeter)
            and isinstance(self.meter, BackgroundMeter)
            and old.background is not None
        ):
            self.meter.background, self.meter.missing = old.background, old.missing
        else:
            self.samples = []
            self.guide(
                0,
                "台を登録中" if kind is Meter else "背景を登録中",
                "物と手を枠の外に出してください。",
            )
        self.clear()

    def advance(self):
        if (
            isinstance(self.meter, (FreeMeter, ObjectMeter))
            and not self.drag_start
            and not self.result
            and monotonic() - self.last < 0.5
        ):
            self.meter.advance()
            if isinstance(self.meter, ObjectMeter) and self.meter.result:
                self.finish_object()

    def finish_object(self):
        meter = self.meter
        self.display(meter.result)
        self.guide(2, "3Dモデルを生成中", "測定が終わりました。")
        self.root.update_idletasks()
        try:
            self.model = reconstruct(
                meter.front_mask, meter.side_mask, meter.result.dimensions
            )
            self.yaw = 0.62
            self.show(preview(self.model, self.yaw))
            self.folder = save_model(self.model, LOG.parent / "models")
            self.guide(
                2,
                "採寸完了",
                "推定3Dモデルを保存しました。左右にドラッグすると回転します。",
            )
        except (ValueError, OSError, RuntimeError) as exc:
            self.guide(2, "3D保存エラー", f"寸法は保存できます。{exc}")
        self.controls(True)

    def measure(self, rgb, depth):
        meter = self.meter
        general = isinstance(meter, ObjectMeter)
        self.display()
        if isinstance(meter, BackgroundMeter) and meter.front is not None:
            self.outputs[0].config(text=f"{meter.front[0] * 100:.1f}")
            self.outputs[2].config(text=f"{meter.front[1] * 100:.1f}")
        if self.drag_start:
            self.controls()
            cv2.rectangle(rgb, self.drag_start, self.drag_end, (255, 210, 127), 2)
            return
        if general and meter.crop:
            a, b, c, d = meter.crop
            cv2.rectangle(rgb, (a, b), (c, d), (255, 210, 127), 2)
        box = meter.update(depth, rgb) if general else meter.update(depth)
        if general and box:
            self.finish_object()
            return
        if isinstance(meter, FreeMeter) and meter.phase == "回転待ち":
            self.guide(1, "箱を横に90度回す", "一度枠から外し、側面を映してください。")
            self.controls(manual="側面に進む")
            return
        if not meter.history:
            self.controls()
            self.guide(
                1, "横に90度回す", "正面を記録しました。側面を映して止めてください。"
            )
            return
        outline = meter.history[-1].outline
        if isinstance(meter, CornerMeter):
            cv2.line(rgb, outline[0], outline[3], (99, 227, 192), 2)
        ready = box is not None or (general and meter.section is not None)
        cv2.polylines(
            rgb,
            [outline],
            True,
            (99, 227, 192) if ready else (255, 210, 127),
            3,
            cv2.LINE_AA,
        )
        if box:
            self.display(box)
            self.controls(True)
            hint = (
                "区分の境界付近です。メジャーで確認してください。"
                if values(box.dimensions)[-1] == "要確認"
                else "緑の輪郭と箱の端が合っているか確認してください。"
            )
            self.guide(2, "採寸完了", hint)
        elif general:
            side = meter.front is not None
            dims = (meter.section or meter.history[-1]).dimensions
            if not side or (ready and meter.changed):
                self.outputs[int(side)].config(text=f"{dims[0] * 100:.1f}")
            self.outputs[2].config(text=f"{dims[1] * 100:.1f}")
            if side and not (ready and meter.changed):
                self.guide(
                    1,
                    "横に90度回す",
                    "上下を変えずに回し、側面で止めます。自動で進まない場合は下のボタンで確定できます。",
                )
            else:
                self.guide(
                    int(side),
                    "そのまま止める",
                    ("側面" if side else "正面") + "を自動で測定しています。",
                )
            self.controls(
                manual="側面を確定" if ready and side and not meter.changed else None
            )
        else:
            self.controls()
            self.guide(1, "そのまま止める", "緑の輪郭が出るまでお待ちください。")

    def process(self, rgb, depth):
        if self.result and isinstance(self.meter, BackgroundMeter):
            return
        if self.samples is not None:
            self.samples.append(depth)
            if len(self.samples) == 18:
                samples, self.samples = self.samples, None
                try:
                    self.meter.calibrate(samples)
                    self.root.title("RealSense  /  自動採寸  /  準備完了")
                except NotReady as error:
                    self.guide(0, "登録をやり直す", str(error))
        elif (
            getattr(self.meter, "background", None) is not None
            or getattr(self.meter, "plane", None) is not None
        ):
            try:
                self.measure(rgb, depth)
                if self.model is not None:
                    return
            except NotReady as error:
                self.controls()
                side = getattr(self.meter, "front", None) is not None
                title = "側面を映す" if side else "物を中央に映す"
                if isinstance(self.meter, Meter):
                    title = "箱を台に置く"
                if isinstance(self.meter, CornerMeter):
                    title = "箱の角を中央に映す"
                self.guide(
                    int(side or isinstance(self.meter, (Meter, CornerMeter))),
                    title,
                    str(error),
                )
            if isinstance(self.meter, BackgroundMeter):
                cv2.drawMarker(
                    rgb, (320, 240), (99, 227, 192), markerSize=20, thickness=2
                )
        rgb[~self.meter.area] //= 2
        for x, sx in ((MARGIN, 1), (639 - MARGIN, -1)):
            for y, sy in ((MARGIN, 1), (479 - MARGIN, -1)):
                for dx, dy in ((sx, 0), (0, sy)):
                    cv2.line(
                        rgb, (x, y), (x + dx * 26, y + dy * 26), (228, 251, 248), 3
                    )
        self.show(rgb)

    def tick(self):
        try:
            data = self.camera.read()
            if data is not None:
                self.last = monotonic()
                self.process(*data)
            elif monotonic() - self.last > 1 and not (
                self.result and isinstance(self.meter, BackgroundMeter)
            ):
                self.display()
                self.controls()
                self.meter.history.clear()
                self.guide(0, "映像を待っています", "USB接続を確認してください。")
                if monotonic() - self.last > 5:
                    raise RuntimeError("timeout")
        except (RuntimeError, cv2.error):
            self.online = False
            self.controls_offline()
            return
        self.root.after(12, self.tick)

    def controls_offline(self):
        self.control_state = None
        self.guide(0, "カメラに再接続", "USB接続を確認し、再接続を押してください。")
        self.mode.config(state="disabled")
        self.next_button.pack_forget()
        self.reset_button.pack_forget()
        self.calibrate.config(text="再接続", command=self.reconnect)

    def reconnect(self):
        try:
            self.camera.close()
        except RuntimeError:
            pass
        try:
            self.camera = Camera(measurement=True)
        except RuntimeError:
            self.guide(
                0, "接続できません", "他のカメラアプリを閉じて再接続してください。"
            )
            return
        self.online = True
        self.last = monotonic()
        self.mode.config(state="normal")
        self.calibrate.config(command=self.register)
        self.register()
        self.tick()


def main():
    root = tk.Tk()
    root.withdraw()
    while True:
        try:
            camera = Camera(measurement=True)
            break
        except RuntimeError:
            if not messagebox.askretrycancel(
                "カメラに接続できません",
                "USB 3接続を確認し、他のカメラアプリを閉じてください。",
            ):
                root.destroy()
                return
    app = None
    try:
        app = MeasureApp(root, camera)
        root.deiconify()
        root.mainloop()
    finally:
        try:
            (app.camera if app else camera).close()
        except RuntimeError:
            pass


if __name__ == "__main__":
    main()
