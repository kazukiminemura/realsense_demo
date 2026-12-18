import sys
from time import monotonic

import cv2
import numpy as np
import pyrealsense2 as rs

WINDOW = "RealSense Live"
WIDTH, HEIGHT, FPS = 640, 480, 30
MAX_METERS = 4.0


def camera_config():
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    for index in (1, 2):
        config.enable_stream(
            rs.stream.infrared, index, WIDTH, HEIGHT, rs.format.y8, FPS
        )
    return config


def depth_view(depth):
    raw = np.asanyarray(depth.get_data())
    intensity = cv2.convertScaleAbs(raw, alpha=255 * depth.get_units() / MAX_METERS)
    image = cv2.applyColorMap(255 - intensity, cv2.COLORMAP_TURBO)
    image[raw == 0] = 0
    center_xy = raw.shape[1] // 2, raw.shape[0] // 2
    distance = depth.get_distance(*center_xy)
    center = f"{distance:.2f} m" if distance else "--"
    cv2.drawMarker(image, center_xy, (255, 255, 255), markerSize=16)
    return image, center


def render(frames, model, fps):
    color = frames.get_color_frame()
    depth = frames.get_depth_frame()
    left = frames.get_infrared_frame(1)
    right = frames.get_infrared_frame(2)
    if not all((color, depth, left, right)):
        return None

    heatmap, center = depth_view(depth)
    canvas = np.full((2 * HEIGHT + 152, 2 * WIDTH + 36, 3), (28, 21, 16), np.uint8)

    def label(text, x, y, size=0.7, ink=(249, 244, 236)):
        cv2.putText(
            canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, 2, cv2.LINE_AA
        )

    accent = (183, 228, 79)
    label(model, 14, 36, 0.9)
    label(f"{WIDTH} x {HEIGHT}    /    {fps:4.1f} FPS", 480, 35, ink=accent)
    label("Q or Esc   /   Exit", 1090, 35, 0.65)
    for index, (title, image) in enumerate(
        (
            ("01   Color", np.asanyarray(color.get_data())),
            ("02   Depth", heatmap),
            ("03   Infrared   /   Left", np.asanyarray(left.get_data())),
            ("04   Infrared   /   Right", np.asanyarray(right.get_data())),
        )
    ):
        x = 12 + (index % 2) * (WIDTH + 12)
        y = 92 + (index // 2) * (HEIGHT + 48)
        label(title, x, y - 12)
        tile = canvas[y : y + HEIGHT, x : x + WIDTH]
        if image.ndim == 2:
            cv2.cvtColor(image, cv2.COLOR_GRAY2BGR, dst=tile)
        else:
            tile[:] = image
    label(f"Center   {center}", WIDTH + 220, 80, 0.65, accent)
    ramp = np.linspace(255, 0, 140, dtype=np.uint8)
    canvas[65:79, 1100:1240] = cv2.applyColorMap(ramp[None, :], cv2.COLORMAP_TURBO)
    label("0 m", 1050, 79, 0.55)
    label(f"{MAX_METERS:g} m+", 1250, 79, 0.55)
    return canvas


def preview(pipeline, model):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 855, 722)
    start = last_frame = monotonic()
    count = 0
    fps = 0.0
    while True:
        frames = pipeline.poll_for_frames()
        if frames:
            image = render(frames, model, fps)
            if image is not None:
                cv2.imshow(WINDOW, image)
                last_frame = monotonic()
                count += 1
                elapsed = last_frame - start
                if elapsed >= 1:
                    fps = count / elapsed
                    count = 0
                    start = last_frame
        if cv2.waitKey(3) in (27, ord("q"), ord("Q")):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if monotonic() - last_frame > 5:
            raise RuntimeError("4入力が5秒間そろいませんでした。")


def main():
    pipeline = rs.pipeline()
    profile = pipeline.start(camera_config())
    try:
        preview(pipeline, profile.get_device().get_info(rs.camera_info.name))
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, cv2.error) as error:
        sys.exit(
            f"{error}\nUSB 3接続を確認し、カメラを使用中の他のアプリを閉じてください。"
        )
    except KeyboardInterrupt:
        pass
