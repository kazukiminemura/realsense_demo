"""Depth-seeded GrabCut comparison for aligned BGR and metric depth."""

import cv2
import numpy as np

BACKGROUND = (48, 41, 35)


def remove_background(color, meters, limit):
    result = color.copy()
    result[~((meters > 0) & (meters <= limit))] = BACKGROUND
    return result


def refine_foreground(color, meters, limit):
    # Use depth as a prior. Missing depth near the silhouette is undecided.
    near = ((meters > 0) & (meters <= limit)).astype("uint8")
    if not near.any() or near.all():
        return near
    core = cv2.erode(near, np.ones((7, 7), "uint8"))
    band = cv2.dilate(near, np.ones((21, 21), "uint8"))
    far = (meters > limit + 0.08) | (band == 0)
    if not core.any() or not far.any():
        return near

    # Solve only around uncertain edges, keeping the live preview responsive.
    marks = np.where(near, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
    marks[core > 0] = cv2.GC_FGD
    marks[far] = cv2.GC_BGD
    cv2.setRNGSeed(0)
    cv2.grabCut(color, marks, None, None, None, 1, cv2.GC_INIT_WITH_MASK)
    return marks & 1


def comparison(color, meters, limit):
    h, w = meters.shape
    size = (w // 2, h // 2)
    small = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
    depth = cv2.resize(meters, size, interpolation=cv2.INTER_NEAREST)
    refined = refine_foreground(small, depth, limit)
    alpha = cv2.resize(refined.astype("f"), (w, h))[:, :, None]
    background = np.array(BACKGROUND, dtype="f")
    raw = remove_background(color, meters, limit)
    result = alpha * color + (1 - alpha) * background
    return np.hstack((raw, result)).astype("uint8")
