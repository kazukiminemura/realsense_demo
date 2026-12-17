import numpy as np
import pyrealsense2 as rs

from demo import camera_config, render


class Camera:
    def __init__(self, *, measurement=False):
        self.pipeline = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        self.spatial = None
        if measurement:
            config = rs.config()
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            self.spatial = rs.spatial_filter()
            self.spatial.set_option(rs.option.holes_fill, 0)
        else:
            config = camera_config()
        profile = self.pipeline.start(config)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
        self.matrix = np.array(
            [[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]]
        )
        self.name = profile.get_device().get_info(rs.camera_info.name)

    def read(self, four_views=False, fps=0):
        frames = self.pipeline.poll_for_frames()
        if not frames or not frames.get_color_frame() or not frames.get_depth_frame():
            return None
        if four_views:
            panel = render(frames, self.name, fps)
            return None if panel is None else (panel[:, :, ::-1], None)
        aligned = self.align.process(frames)
        depth = aligned.get_depth_frame()
        if not depth:
            return None
        if self.spatial is not None:
            depth = self.spatial.process(depth).as_depth_frame()
        meters = np.asanyarray(depth.get_data()).astype("f") * depth.get_units()
        meters[meters >= 4] = 0
        rgb = np.asanyarray(frames.get_color_frame().get_data())[:, :, ::-1].copy()
        return rgb, meters

    def close(self):
        self.pipeline.stop()
