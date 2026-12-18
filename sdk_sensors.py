"""Motion sensor fusion and screen-to-camera timing for the SDK viewer."""

from collections import deque
from time import monotonic, time

import cv2
import numpy as np
import pyrealsense2 as rs


class Motion:
    def __init__(self):
        self.sensor = None
        self.rotation = np.eye(3)
        self.last = None
        self.ready = False
        self.status = "IMU非搭載　／　ジャイロと加速度センサーのある機種が必要です"

    def start(self, device):
        for sensor in device.sensors:
            profiles = sensor.get_stream_profiles()
            pair = [
                next(
                    (
                        p
                        for p in profiles
                        if p.stream_type() == kind
                        and p.format() == rs.format.motion_xyz32f
                    ),
                    None,
                )
                for kind in (rs.stream.gyro, rs.stream.accel)
            ]
            if all(pair):
                try:
                    sensor.open(pair)
                    try:
                        sensor.start(self.receive)
                    except RuntimeError:
                        sensor.close()
                        raise
                except RuntimeError as exc:
                    self.status = f"IMU開始失敗　{exc}"
                    return
                self.sensor = sensor
                self.status = "IMUデータを待っています"
                return

    def close(self):
        if self.sensor is not None:
            try:
                self.sensor.stop()
            finally:
                self.sensor.close()
                self.sensor = None

    def receive(self, frame):
        v = frame.as_motion_frame().get_motion_data()
        self.update(
            frame.profile.stream_type(), frame.timestamp, np.array([v.x, v.y, v.z])
        )

    def update(self, kind, timestamp, vector):
        # Camera axes: right, down, forward. At rest acceleration points up.
        if kind == rs.stream.gyro:
            if self.last is not None:
                dt = (timestamp - self.last) / 1000
                if 0 < dt < 0.2:
                    self.rotation = self.rotation @ cv2.Rodrigues(vector * dt)[0]
            self.last = timestamp
        elif 8 < np.linalg.norm(vector) < 11:
            up = self.rotation @ (vector / np.linalg.norm(vector))
            axis = np.cross(up, [0, -1, 0])
            length = np.linalg.norm(axis)
            angle = np.arctan2(length, -up[1])
            axis = axis / length if length > 1e-8 else np.array([1.0, 0, 0])
            weight = 0.02 if self.ready else 1.0
            self.rotation = cv2.Rodrigues(axis * angle * weight)[0] @ self.rotation
            self.ready = True

    def draw(self, color, name):
        if not self.ready or self.last is None:
            return color, f"{name}　{self.status}"
        r = self.rotation
        pitch, yaw, roll = np.degrees(
            [
                np.arcsin(np.clip(-r[1, 2], -1, 1)),
                np.arctan2(r[0, 2], r[2, 2]),
                np.arctan2(r[1, 0], r[1, 1]),
            ]
        )
        image = color.copy()
        center = np.array([320, 240])
        for axis, label, ink in zip(
            r.T, "XYZ", [(60, 80, 255), (90, 245, 90), (255, 180, 60)]
        ):
            end = center + np.rint(130 * axis[:2]).astype(int)
            cv2.arrowedLine(image, center, end, ink, 4)
            cv2.putText(image, label, end, 0, 0.7, ink, 2)
        return (
            image,
            f"ピッチ {pitch:+.1f}°　ヨー {yaw:+.1f}°　ロール {roll:+.1f}°　／　右クリックでリセット",
        )


class Latency:
    def __init__(self):
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        self.detector = cv2.aruco.ArucoDetector(self.dictionary)
        self.sent = {}
        self.samples = deque(maxlen=30)
        self.marker = 0
        self.last_seen = 0

    def draw(self, color):
        now = monotonic()
        _, ids, _ = self.detector.detectMarkers(color)
        if ids is not None:
            for key in ids.ravel():
                start = self.sent.pop(int(key), None)
                if start is not None and now - start < 2:
                    self.samples.append((now - start) * 1000)
                    self.last_seen = now
                    break
        if now - self.last_seen > 1:
            self.samples.clear()
        image = np.full((480, 800, 3), 255, np.uint8)
        marker = cv2.aruco.generateImageMarker(self.dictionary, self.marker, 384)
        image[48:432, 48:432] = marker[:, :, None]
        # Blur the preview to avoid reading a nested marker in the feedback loop.
        small = cv2.resize(color, (32, 24), interpolation=cv2.INTER_AREA)
        image[40:256, 496:784] = cv2.resize(small, (288, 216))
        value = f"{np.median(self.samples):.0f} ms" if self.samples else "-- ms"
        cv2.putText(image, "Screen to camera", (496, 310), 0, 0.8, (60, 60, 60), 2)
        cv2.putText(image, value, (496, 380), 0, 1.55, (80, 115, 10), 3)
        hint = "カメラを左のマーカーに向けてください"
        if self.samples:
            hint = f"画面表示要求 → 映像取得　直近{len(self.samples)}件の中央値　／　右クリックでリセット"
        return image, hint

    def displayed(self, rgb):
        self.sent[self.marker] = monotonic()
        self.marker = (self.marker + 1) % 250
        if rgb.frame_timestamp_domain in (
            rs.timestamp_domain.system_time,
            rs.timestamp_domain.global_time,
        ):
            age = time() * 1000 - rgb.timestamp
            if 0 <= age < 2000:
                return f"　｜　RGB時刻 → 描画要求 {age:.0f} ms"
        return ""
