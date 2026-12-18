"""OpenVINO inference for the official YOLOX-Tiny COCO export."""

import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
LABELS = """person bicycle car motorcycle airplane bus train truck boat traffic-light
fire-hydrant stop-sign parking-meter bench bird cat dog horse sheep cow elephant
bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard
sports-ball kite baseball-bat baseball-glove skateboard surfboard tennis-racket
bottle wine-glass cup fork knife spoon bowl banana apple sandwich orange broccoli
carrot hot-dog pizza donut cake chair couch plant bed dining-table toilet TV
laptop mouse remote keyboard phone microwave oven toaster sink refrigerator
book clock vase scissors teddy-bear hair-dryer toothbrush""".split()


def load_detector():
    import openvino as ov

    path = Path(sys.prefix) / "sdk_models" / "yolox_tiny.onnx"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        with urlopen(URL, timeout=20) as response:
            data = response.read(21_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("モデルの検証に失敗しました")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    return ov.Core().compile_model(str(path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})


def grid():
    levels = []
    for stride in (8, 16, 32):
        n = 416 // stride
        y, x = np.indices((n, n))
        levels.append(np.column_stack((x.ravel(), y.ravel(), np.full(n * n, stride))))
    return np.vstack(levels)


GRID = grid()


def detect(model, color, threshold):
    h, w = color.shape[:2]
    scale = 416 / max(w, h)
    padded = np.full((416, 416, 3), 114, np.uint8)
    padded[: int(h * scale), : int(w * scale)] = cv2.resize(
        color, (int(w * scale), int(h * scale))
    )
    raw = model(cv2.dnn.blobFromImage(padded))[0][0]
    classes = raw[:, 5:].argmax(axis=1)
    scores = raw[:, 4] * raw[np.arange(len(raw)), classes + 5]
    mask = scores > threshold
    out = color.copy()
    if not mask.any():
        return out, 0
    rows, cells = raw[mask], GRID[mask]
    scores, classes = scores[mask], classes[mask]
    stride = cells[:, 2:] / scale
    size = np.exp(rows[:, 2:4]) * stride
    origin = (rows[:, :2] + cells[:, :2]) * stride - size / 2
    boxes = np.column_stack((origin, size)).round().astype(int)
    keep = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), scores.tolist(), classes.tolist(), threshold, 0.45
    )
    for i in keep:
        x, y, bw, bh = boxes[i]
        label = f"{LABELS[classes[i]]} {scores[i]:.0%}"
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (70, 235, 180), 2)
        pos = (max(0, x), max(18, y - 5))
        for ink, width in [((0, 0, 0), 3), ((70, 235, 180), 1)]:
            cv2.putText(
                out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, width, cv2.LINE_AA
            )
    return out, len(keep)
