import tkinter as tk

import cv2
import numpy as np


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
