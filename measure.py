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
from sizing import MARGIN, STABLE_FRAMES, Meter, NotReady


BG = "#0c1623"
PANEL = "#172637"
FG = "#f3f8ff"
MUTED = "#adc2d6"
MINT = "#63e3c0"
GOLD = "#ffd27f"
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
    def __init__(self, root, camera):
        self.root = root
        self.camera = camera
        self.meter = ObjectMeter(camera.matrix)
        self.drag_start = None
        self.drag_end = None
        self.samples = None
        self.result = None
        self.last = monotonic()
        self.online = True
        root.title("RealSense  /  OBJECT METER")
        root.configure(bg=BG)
        root.resizable(False, False)
        root.bind("<Escape>", lambda _: root.destroy())
        root.bind("c", self.register)
        root.bind("f", self.switch)
        root.bind("g", self.general)
        root.bind("t", self.table)
        root.bind("r", self.reset)
        root.bind("n", self.advance)
        root.bind("s", self.save)
        self.build()
        self.tick()

    def build(self):
        def label(parent, title, size=11, color=FG, bg=BG):
            return tk.Label(
                parent, text=title, bg=bg, fg=color, font=("Yu Gothic UI", size, "bold")
            )

        def button(title, action, primary=False):
            b = tk.Button(
                controls,
                text=title,
                command=action,
                bg=MINT if primary else PANEL,
                fg=BG if primary else FG,
                disabledforeground="#75869c",
                relief="flat",
                activebackground="#9ef3dc",
                cursor="hand2",
                padx=10,
                pady=8,
                font=("Yu Gothic UI", 11, "bold"),
            )
            b.pack(side="left", padx=(0, 10))
            return b

        head = tk.Frame(self.root, bg=BG)
        head.pack(fill="x", padx=20, pady=10)
        label(head, "OBJECT METER", 18, MINT).pack(side="left")
        label(head, "   /   自動採寸", 13).pack(side="left")
        self.sensor = label(head, self.camera.name, 10, MUTED)
        self.sensor.pack(side="right")
        body = tk.Frame(self.root, bg=BG)
        body.pack(padx=20)
        self.view = tk.Label(body, bg=BG, bd=0)
        self.view.pack(side="left")
        self.view.bind("<ButtonPress-1>", self.start_crop)
        self.view.bind("<B1-Motion>", self.move_crop)
        self.view.bind("<ButtonRelease-1>", self.end_crop)
        panel = tk.Frame(body, bg=PANEL, width=314, height=480)
        panel.pack_propagate(False)
        panel.pack(side="left", padx=(14, 0))
        self.badge = label(panel, "台なし   /   背景の登録待ち", 13, GOLD, PANEL)
        self.badge.pack(anchor="w", padx=18, pady=15)
        self.outputs = []
        self.names = []
        for i, title in enumerate(
            ("幅（長辺）", "奥行き（短辺）", "高さ", "3辺合計", "サイズ目安")
        ):
            row = tk.Frame(panel, bg=PANEL)
            row.pack(fill="x", padx=16, pady=7)
            caption = label(row, title, 11, MUTED, PANEL)
            caption.pack(side="left")
            self.names.append(caption)
            v = label(row, "—", 20, MINT if i >= 3 else FG, PANEL)
            v.pack(side="right")
            self.outputs.append(v)
        label(panel, "単位  cm    /    重量は判定対象外", 10, MUTED, PANEL).pack(
            side="bottom", pady=16
        )
        self.status = label(
            self.root,
            "まもなく背景を自動登録します。カメラを固定し、物と手を画面から外してください",
            12,
        )
        self.status.pack(anchor="w", padx=18, pady=10)
        controls = tk.Frame(self.root, bg=BG)
        controls.pack(fill="x", padx=20, pady=(0, 16))
        self.calibrate = button("背景を登録 C", self.register, True)
        self.general_button = button("一般物 G", self.general)
        self.switch_button = button("箱 F", self.switch)
        self.table_button = button("台を登録 T", self.table)
        self.next_button = button("側面へ N", self.advance)
        self.next_button.config(state="disabled")
        self.reset_button = button("リセット R", self.reset)
        self.save_button = button("CSV に保存   S", self.save)
        self.save_button.config(state="disabled")
        self.open_button = button(
            "保存先を開く", lambda: os.startfile(LOG.parent.resolve())
        )
        if not LOG.exists():
            self.open_button.config(state="disabled")
        self.note = label(controls, "Esc  終了", 10, MUTED)
        self.note.pack(side="right")
        self.set_mode()

    def set_mode(self):
        general = isinstance(self.meter, ObjectMeter)
        for label, name in zip(
            self.names,
            ("幅（正面）", "奥行き（側面）")
            if general
            else ("幅（長辺）", "奥行き（短辺）"),
        ):
            label.config(text=name)
        self.switch_button.config(
            text="箱・2回 F" if isinstance(self.meter, CornerMeter) else "箱・斜め F"
        )
        self.next_button.config(text="正面確定 N" if general else "側面へ N")
        self.drag_start = self.drag_end = None

    def start_crop(self, e):
        if isinstance(self.meter, ObjectMeter) and not self.result:
            self.drag_start = self.drag_end = (e.x, e.y)

    def move_crop(self, e):
        if self.drag_start:
            self.drag_end = (e.x, e.y)

    def end_crop(self, e):
        if self.drag_start:
            self.meter.select(self.drag_start, (e.x, e.y))
            self.drag_start = None

    def display(self, box=None):
        self.result = box
        data = values(box.dimensions) if box else ["—"] * 5
        for widget, value in zip(self.outputs, data):
            widget.config(text=value)
        self.save_button.config(state="normal" if box else "disabled")

    def save(self, event=None):
        if not self.result or (
            not isinstance(self.meter, BackgroundMeter)
            and monotonic() - self.last > 0.5
        ):
            return
        try:
            path = (
                LOG.with_name("objects.csv")
                if isinstance(self.meter, ObjectMeter)
                else LOG
            )
            append_csv(path, self.result.dimensions)
            self.open_button.config(state="normal")
            self.note.config(
                text=f"{datetime.now():%H:%M:%S} 保存済み",
                fg=MINT,
            )
        except OSError:
            messagebox.showerror(
                "保存エラー",
                "CSVの書き込みに失敗しました。ファイルを閉じて再試行してください。",
            )

    def reset(self, event=None):
        if (
            isinstance(self.meter, BackgroundMeter)
            and self.meter.background is not None
        ):
            self.meter.reset()
            self.set_mode()
            self.sensor.config(text=self.camera.name)
            self.display()
            self.next_button.config(state="disabled")
            self.note.config(text="Esc  終了", fg=MUTED)

    def advance(self, event=None):
        if (
            isinstance(self.meter, (FreeMeter, ObjectMeter))
            and monotonic() - self.last < 0.5
            and not self.drag_start
        ):
            self.meter.advance()
            if isinstance(self.meter, ObjectMeter) and self.meter.result:
                self.display(self.meter.result)
                self.next_button.config(state="disabled")
                self.badge.config(text="外寸の推定完了", fg=MINT)
                self.status.config(text="推定値です。S でCSVに保存、R で再測定できます")

    def table(self, event=None):
        self.begin(Meter, "台")

    def register(self, event=None):
        self.begin(ObjectMeter, "背景")

    def general(self, event=None):
        if not isinstance(self.meter, BackgroundMeter) or self.meter.background is None:
            self.register()
        else:
            self.change_mode(ObjectMeter)

    def switch(self, event=None):
        self.change_mode(
            FreeMeter if isinstance(self.meter, CornerMeter) else CornerMeter
        )

    def change_mode(self, kind):
        old = self.meter
        if not isinstance(old, BackgroundMeter) or old.background is None:
            return
        self.meter = kind(self.camera.matrix)
        self.meter.background = old.background
        self.meter.missing = old.missing
        self.reset()

    def begin(self, kind, name):
        if not self.online:
            return
        self.meter = kind(self.camera.matrix)
        self.root.title(f"RealSense  /  OBJECT METER  /  {name}を登録中")
        self.next_button.config(state="disabled")
        self.set_mode()
        self.switch_button.config(state="disabled")
        self.reset_button.config(
            state="normal" if issubclass(kind, BackgroundMeter) else "disabled"
        )
        self.sensor.config(text=self.camera.name)
        self.note.config(text="Esc  終了", fg=MUTED)
        self.samples = []
        self.display()
        self.badge.config(text=f"{name}を登録中", fg=GOLD)
        self.status.config(text="物と手を外したままお待ちください")

    def general_view(self, rgb, depth):
        meter = self.meter
        if self.drag_start:
            cv2.rectangle(rgb, self.drag_start, self.drag_end, (255, 210, 127), 2)
            self.next_button.config(state="disabled")
            return
        if meter.crop:
            x1, y1, x2, y2 = meter.crop
            cv2.rectangle(rgb, (x1, y1), (x2, y2), (255, 210, 127), 2)
        self.display()
        if meter.front is not None:
            self.outputs[0].config(text=f"{meter.front[0] * 100:.1f}")
            self.outputs[2].config(text=f"{meter.front[1] * 100:.1f}")
        meter.update(depth)
        section = meter.section
        self.next_button.config(
            text=f"{meter.phase}確定 N",
            state="normal" if section else "disabled",
        )
        outline = meter.history[-1].outline
        cv2.polylines(
            rgb,
            [outline],
            True,
            (99, 227, 192) if section else (255, 210, 127),
            2,
            cv2.LINE_AA,
        )
        x, y, w, h = cv2.boundingRect(outline)
        cv2.rectangle(rgb, (x, y), (x + w, y + h), (200, 220, 244), 1)
        dims = (section or meter.history[-1]).dimensions
        self.outputs[0 if meter.front is None else 1].config(
            text=f"{dims[0] * 100:.1f}"
        )
        self.outputs[2].config(text=f"{dims[1] * 100:.1f}")
        self.badge.config(
            text=f"一般物   /   {meter.phase}   {len(meter.history)} / {STABLE_FRAMES}",
            fg=MINT if section else GOLD,
        )
        self.status.config(
            text=(
                "輪郭を確認して N で正面確定。手が含まれる場合は物だけをドラッグで囲みます"
                if meter.front is None
                else "上下を変えず横に90度回し、側面の輪郭を確認して N で確定します"
            )
            if section
            else "輪郭が安定するまで静止してください。ドラッグで範囲指定、クリックで解除"
        )

    def handheld(self, rgb, depth):
        meter = self.meter
        if meter.background is None:
            return
        if isinstance(meter, ObjectMeter):
            self.general_view(rgb, depth)
            return
        box = meter.update(depth)
        self.next_button.config(
            state="normal" if meter.phase == "回転待ち" else "disabled"
        )
        if meter.front is not None:
            self.sensor.config(
                text=f"正面   {meter.front[0] * 100:.1f} × {meter.front[1] * 100:.1f} cm"
            )
        if meter.phase == "回転待ち":
            self.badge.config(text="正面を記録しました", fg=MINT)
            self.status.config(
                text="箱を一度枠から外し、横に90度回して側面を映します。枠から外せない場合は回して N"
            )
            return
        if meter.history:
            outline = meter.history[-1].outline
            if isinstance(meter, CornerMeter):
                cv2.line(rgb, outline[0], outline[3], (99, 227, 192), 2)
            cv2.polylines(
                rgb,
                [outline],
                True,
                (99, 227, 192) if box else (255, 210, 127),
                3,
                cv2.LINE_AA,
            )
        if box:
            self.display(box)
            self.badge.config(text="採寸完了   /   画像を固定中", fg=MINT)
            caution = (
                "境界付近のためメジャーで確認。 "
                if values(box.dimensions)[-1] == "要確認"
                else ""
            )
            self.status.config(text=caution + "S で保存、R で次の箱を測定します")
        else:
            self.badge.config(
                text=f"{meter.phase}   {len(meter.history)} / {STABLE_FRAMES}", fg=GOLD
            )
            self.status.config(
                text="そのまま箱の角を中央で止めてください"
                if isinstance(meter, CornerMeter)
                else f"箱の{meter.phase}をカメラに向け、水平に保ってください"
            )

    def process(self, rgb, depth):
        if isinstance(self.meter, BackgroundMeter) and self.result is not None:
            return
        if self.samples is not None:
            self.samples.append(depth)
            if len(self.samples) == 18:
                samples, self.samples = self.samples, None
                try:
                    self.meter.calibrate(samples)
                    if isinstance(self.meter, BackgroundMeter):
                        self.switch_button.config(state="normal")
                    if isinstance(self.meter, Meter):
                        self.sensor.config(
                            text=f"{self.camera.name}    /    台まで {self.meter.plane[1] * 100:.1f} cm"
                        )
                    self.badge.config(text="登録完了", fg=MINT)
                    mode = "台" if isinstance(self.meter, Meter) else "背景"
                    self.root.title(f"RealSense  /  OBJECT METER  /  {mode}登録済み")
                except NotReady as error:
                    self.root.title("RealSense  /  OBJECT METER  /  再登録してください")
                    self.sensor.config(text=self.camera.name)
                    self.badge.config(text="再登録が必要です", fg=GOLD)
                    self.status.config(text=str(error))
        elif isinstance(self.meter, BackgroundMeter):
            try:
                self.handheld(rgb, depth)
            except NotReady as error:
                self.next_button.config(state="disabled")
                self.badge.config(text=f"台なし   /   {self.meter.phase}待ち", fg=GOLD)
                self.status.config(text=str(error))
            cv2.drawMarker(rgb, (320, 240), (99, 227, 192), markerSize=22, thickness=2)
        elif self.meter.plane is not None:
            try:
                box = self.meter.update(depth)
                self.display(box)
                corners = self.meter.history[-1].outline
                color = (99, 227, 192) if box else (255, 210, 127)
                cv2.polylines(rgb, [corners], True, color, 3, cv2.LINE_AA)
                for point in corners:
                    cv2.circle(rgb, point, 5, color, -1)
                if box:
                    self.badge.config(text="採寸完了", fg=MINT)
                    self.status.config(
                        text="区分の境界から1 cm以内です。メジャーで3辺を確認してください"
                        if values(box.dimensions)[-1] == "要確認"
                        else "緑の線が箱の上面と一致していることを確認し、必要なら保存してください"
                    )
                else:
                    self.badge.config(
                        text=f"安定確認中    {len(self.meter.history)} / {STABLE_FRAMES}",
                        fg=GOLD,
                    )
                    self.status.config(text="箱から手を離し、動かさずにお待ちください")
            except NotReady as error:
                self.display()
                self.badge.config(text="測定待ち", fg=GOLD)
                self.status.config(text=str(error))
        rgb[~self.meter.area] //= 2
        cv2.rectangle(
            rgb, (MARGIN, MARGIN), (639 - MARGIN, 479 - MARGIN), (208, 230, 248), 1
        )
        self.image = tk.PhotoImage(
            data=b"P6\n640 480\n255\n" + rgb.tobytes(), format="PPM"
        )
        self.view.config(image=self.image)

    def tick(self):
        try:
            data = self.camera.read()
            if data is not None:
                self.last = monotonic()
                self.process(*data)
            elif monotonic() - self.last > 0.5 and not (
                isinstance(self.meter, BackgroundMeter) and self.result
            ):
                self.display()
                self.meter.history.clear()
                self.samples = None
                self.badge.config(text="映像待ち", fg=GOLD)
                self.status.config(text="カメラの接続を確認してください")
                if monotonic() - self.last > 5:
                    raise RuntimeError("timeout")
        except (RuntimeError, cv2.error):
            self.online = False
            self.display()
            self.calibrate.config(state="disabled")
            self.table_button.config(state="disabled")
            self.badge.config(text="取得停止", fg=GOLD)
            self.status.config(
                text="映像を取得できません。接続を確認して再起動してください"
            )
            return
        self.root.after(12, self.tick)


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        camera = Camera()
    except RuntimeError as error:
        messagebox.showerror(
            "接続エラー",
            f"3Dスキャンやゲームを閉じ、USB 3接続を確認してください。\n{error}",
        )
        root.destroy()
        return
    try:
        app = MeasureApp(root, camera)
        initial = app.meter
        root.after(2500, lambda: app.register() if app.meter is initial else None)
        root.deiconify()
        root.mainloop()
    finally:
        camera.close()


if __name__ == "__main__":
    main()
