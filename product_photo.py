"""Local product photos. Input is unannotated RGB and a registered depth mask."""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def cutout(rgb, mask):
    """Refine only a narrow band around the depth boundary using image colors."""
    h, w = rgb.shape[:2]
    coarse = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")
    )
    seed = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    x, y, bw, bh = cv2.boundingRect(seed)
    if bw < 2 or bh < 2:
        raise ValueError("商品の輪郭がありません")
    pad = max(16, round(max(bw, bh) * 0.08))
    roi = np.s_[max(0, y - pad) : y + bh + pad, max(0, x - pad) : x + bw + pad]
    image = rgb[roi].copy()
    seed = seed[roi]
    radius = max(2, round(4 * w / mask.shape[1]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    core = cv2.erode(seed, kernel)
    outer = cv2.dilate(seed, kernel)
    alpha = seed
    if core.any() and not outer.all():
        labels = np.where(seed, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
        labels[core > 0] = cv2.GC_FGD
        labels[outer == 0] = cv2.GC_BGD
        try:
            cv2.grabCut(image, labels, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
            refined = labels & 1
            if 0.75 * seed.sum() <= refined.sum() <= 1.25 * seed.sum():
                alpha = refined
        except cv2.error:
            # A flat-color subject can leave GrabCut without a usable color model.
            pass
    # Feather inwards so a colored background does not bleed into white exports.
    alpha = alpha * cv2.GaussianBlur(alpha * 255, (5, 5), 0.9)
    rgba = np.dstack((image, alpha))
    rgba[alpha == 0, :3] = 0
    side = max(image.shape[:2])
    square = np.zeros((side, side, 4), np.uint8)
    dy, dx = (side - image.shape[0]) // 2, (side - image.shape[1]) // 2
    square[dy : dy + image.shape[0], dx : dx + image.shape[1]] = rgba
    return image, square


def save_picture(path, image):
    code = cv2.COLOR_RGBA2BGRA if image.shape[2] == 4 else cv2.COLOR_RGB2BGR
    ok, encoded = cv2.imencode(
        path.suffix,
        cv2.cvtColor(image, code),
        [cv2.IMWRITE_JPEG_QUALITY, 96] if path.suffix == ".jpg" else [],
    )
    if not ok:
        raise OSError("画像を変換できません")
    path.write_bytes(encoded.tobytes())


class ProductPhotos:
    def __init__(self):
        self.folder = None
        self.previews = {}
        self.error = None

    def take(self, root, name, rgb, mask):
        if name in self.previews or self.error:
            return
        try:
            original, rgba = cutout(rgb, mask)
            a = rgba[:, :, 3:4].astype("f") / 255
            white = np.rint(rgba[:, :, :3] * a + 255 * (1 - a)).astype("uint8")
            if self.folder is None:
                folder = Path(root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                folder.mkdir(parents=True)
                self.folder = folder
            save_picture(self.folder / f"{name}_original.jpg", original)
            save_picture(self.folder / f"{name}_transparent.png", rgba)
            save_picture(self.folder / f"{name}_white.jpg", white)
            pic = np.full((480, 640, 3), 255, np.uint8)
            pic[:, 80:560] = cv2.resize(white, (480, 480), interpolation=cv2.INTER_AREA)
            self.previews[name] = pic
        except (OSError, ValueError, cv2.error) as error:
            self.error = str(error)
