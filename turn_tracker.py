"""Estimate yaw from surface features with depth, ignoring translation."""

import cv2
import numpy as np


class TurnTracker:
    def __init__(self):
        self.angle = 0.0
        self.previous = None
        self.tracked = 0
        self.moving = False

    def observe(self, rgb, depth, rays, mask):
        self.moving = False
        if rgb is None:
            return
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        previous = self.previous
        self.previous = (gray, depth, mask)
        if previous is None:
            return
        old, old_z, old_mask = previous
        points = cv2.goodFeaturesToTrack(
            old, 160, 0.012, 6, mask=cv2.erode(old_mask, np.ones((7, 7), "uint8"))
        )
        if points is None or len(points) < 9:
            return
        new, ok, _ = cv2.calcOpticalFlowPyrLK(old, gray, points, None)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, old, new, None)
        a = np.rint(points[:, 0]).astype(int)
        b = np.rint(new[:, 0]).astype(int)
        good = (ok & rev).ravel().astype(bool)
        good &= np.linalg.norm((back - points)[:, 0], axis=1) < 1.0
        good &= ((b >= 0) & (b < [gray.shape[1], gray.shape[0]])).all(axis=1)
        a, b = a[good], b[good]
        use = mask[b[:, 1], b[:, 0]] != 0
        if use.sum() < 9:
            return

        def plane(p, z):
            x, y = p[use].T
            return (rays[y, x] * z[y, x, None])[:, [0, 2]]

        start, end = plane(a, old_z), plane(b, depth)
        if np.ptp(start[:, 0]) < 0.025:
            return
        transform, inliers = cv2.estimateAffinePartial2D(
            start, end, ransacReprojThreshold=0.005
        )
        if transform is None or inliers.sum() < max(8, len(start) * 0.65):
            return
        cosine, sine = transform[:, 0]
        step = np.degrees(np.arctan2(sine, cosine))
        if abs(step) < 20 and 0.92 < np.hypot(cosine, sine) < 1.08:
            self.moving = abs(step) > 0.8
            self.angle += step
            self.tracked += 1
