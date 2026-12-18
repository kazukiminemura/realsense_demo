"""Local RGB-D product segmentation for the measurement preview."""

import cv2
import numpy as np

from sizing import NotReady


def curved_region(rgb, depth, clean, seed, guided):
    """Keep stepped surfaces and slender parts without filling concavities."""
    x, y = seed
    near = (clean > 0) & (np.abs(clean - clean[y, x]) < 0.21)
    # Only extrapolate across missing depth, never over a measured background.
    surface = clean.copy()
    if np.any(depth == 0):
        distance, labels = cv2.distanceTransformWithLabels(
            (~near).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        holes = (depth == 0) & (distance <= 12)
        if holes.any():
            owners = np.zeros(labels.max() + 1, dtype=np.intp)
            owners[labels[near]] = np.flatnonzero(near)
            source = owners[labels[holes]]
            delta = cv2.absdiff(rgb[holes], rgb.reshape(-1, 3)[source])
            similar = delta.max(axis=1) <= 38
            dest = np.flatnonzero(holes)[similar]
            surface.flat[dest] = clean.flat[source[similar]]
            near.flat[dest] = True
    _, parts = cv2.connectedComponents(near.astype("uint8"))
    selected = parts == parts[y, x]
    if not guided:
        # A connected sleeve or person reaching the frame needs the tighter cut.
        if selected[[0, -1]].any() or selected[:, [0, -1]].any():
            return None
        low, high = np.percentile(surface[selected], [3, 97])
        if high - low < 0.04:
            return None
    return selected.astype("uint8"), surface


def segment(rgb, depth, foreground, reach, guided=False):
    """Select a substantial central depth component, then cut along color edges."""
    clean = cv2.medianBlur(np.where(foreground, depth, 0).astype("f"), 3)
    support = (clean > 0).astype("uint8")
    # Ignore isolated speckle at the crosshair.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(support)
    if n < 2 or stats[1:, 4].max() < 180:
        raise NotReady("物を中央に映し、背景から離してください。")
    support[stats[labels, 4] < 180] = 0
    clean[support == 0] = 0
    h, w = depth.shape
    yy, xx = np.nonzero(support)
    distances = (xx - w // 2) ** 2 + (yy - h // 2) ** 2
    i = distances.argmin()
    if distances[i] > max(40, min(w, h) * reach) ** 2:
        raise NotReady("物を中央に寄せるか、ドラッグで囲んでください。")
    seed = int(xx[i]), int(yy[i])
    if rgb is not None:
        curved = curved_region(rgb, depth, clean, seed, guided)
        if curved is not None:
            return curved
    filled = np.zeros((h + 2, w + 2), "uint8")
    cv2.floodFill(
        clean, filled, seed, 0.0, 0.026, 0.026, flags=8 | cv2.FLOODFILL_MASK_ONLY
    )
    region = filled[1:-1, 1:-1].copy()
    if rgb is not None and region.sum() >= 180:
        # A depth gap or a small step on the product must not split its silhouette.
        z = clean[seed[1], seed[0]]
        nearby = (support & (np.abs(clean - z) < 0.065)).astype("uint8")
        joined = cv2.morphologyEx(
            nearby | region, cv2.MORPH_CLOSE, np.ones((7, 7), "uint8")
        )
        _, parts = cv2.connectedComponents(joined)
        region = refine(rgb, (parts == parts[seed[1], seed[0]]).astype("uint8"), seed)
    return region, clean


def refine(rgb, region, seed):
    """GrabCut with depth-derived foreground, boundary, and background seeds."""
    x, y, w, h = cv2.boundingRect(region)
    left, top = max(0, x - 10), max(0, y - 10)
    box = np.s_[top : y + h + 10, left : x + w + 10]
    mask = region[box]
    scale = min(1.0, 180 / max(mask.shape))
    size = tuple(max(1, round(dim * scale)) for dim in mask.shape[::-1])
    image = cv2.resize(rgb[box], size, interpolation=cv2.INTER_AREA)
    small = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    pos = (
        min(size[0] - 1, round((seed[0] - left) * scale)),
        min(size[1] - 1, round((seed[1] - top) * scale)),
    )
    inside = cv2.distanceTransform(small, cv2.DIST_L2, 3)
    radius = inside.max()
    if radius < 3:
        return region
    band = cv2.dilate(small, np.ones((7, 7), "uint8"))
    if band.all():
        return region
    marks = np.where(band, cv2.GC_PR_BGD, cv2.GC_BGD).astype("uint8")
    marks[inside > radius * 0.08] = cv2.GC_PR_FGD
    # Narrow protrusions (a wrist, sleeve or fingertips) must compete on color.
    core = (inside > radius * 0.36).astype("uint8")
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 3)
    marks[(small != 0) & (distance > radius * 0.62)] = cv2.GC_PR_BGD
    marks[inside > radius * 0.55] = cv2.GC_FGD
    cv2.circle(marks, pos, 2, cv2.GC_FGD, -1)
    try:
        # Make the color cluster initialization repeatable between camera frames.
        cv2.setRNGSeed(0)
        cv2.grabCut(image, marks, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return region
    _, parts = cv2.connectedComponents(marks & 1)
    selected = (parts == parts[pos[1], pos[0]]).astype("uint8")
    if selected.sum() < small.sum() * 0.45 or selected.sum() > small.sum() * 1.22:
        return region
    # Keep full resolution where depth and RGB agree.
    selected = cv2.resize(
        selected, mask.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT
    )
    if np.count_nonzero(selected != mask) < 0.04 * mask.sum():
        return region
    result = np.zeros_like(region)
    result[box] = selected
    return result
