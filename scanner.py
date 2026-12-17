"""Metric RGB-D reconstruction. Camera coordinates are right, down, forward."""

from copy import deepcopy
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh


class TrackingError(ValueError):
    pass


def center_distance(depth):
    y, x = np.array(depth.shape) // 2
    patch = depth[y - 6 : y + 7, x - 6 : x + 7]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size >= 20 else 0.0


def estimate_pose(previous, current, camera):
    """Estimate previous-to-current transform, rejecting inconsistent depth."""
    gray, depth = previous
    new_gray, new_depth = current
    lost = TrackingError("追跡できません。直前の位置に戻し、ゆっくり動かしてください")
    points = cv2.goodFeaturesToTrack(
        gray, 900, 0.008, 8, mask=(depth > 0).astype("uint8")
    )
    if points is None or len(points) < 24:
        raise TrackingError(
            "特徴点が不足しています。模様のある背景を入れて再開してください"
        )
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray, new_gray, points, None)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(new_gray, gray, moved, None)
    valid = (ok & returned).ravel().astype(bool)
    valid &= np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 1.0
    h, w = depth.shape
    xy = moved.reshape(-1, 2)
    valid &= ((xy >= 0) & (xy < [w - 1, h - 1])).all(axis=1)
    if valid.sum() < 24:
        raise lost
    a = points.reshape(-1, 2)[valid]
    b = xy[valid]
    z = depth[tuple(np.rint(a).astype(int).T[::-1])]
    xyz = (np.column_stack((a, np.ones(len(a)))) @ np.linalg.inv(camera).T) * z[:, None]
    success, rot, trans, inliers = cv2.solvePnPRansac(
        xyz,
        b,
        camera,
        None,
        reprojectionError=2.0,
        iterationsCount=100,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or len(inliers) < max(20, 0.5 * len(a)):
        raise lost
    ids = inliers.ravel()
    rot, trans = cv2.solvePnPRefineLM(xyz[ids], b[ids], camera, None, rot, trans)
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rot)[0]
    pose[:3, 3] = trans.ravel()
    predicted = xyz[ids] @ pose[2, :3] + pose[2, 3]
    observed = new_depth[tuple(np.rint(b[ids]).astype(int).T[::-1])]
    if (
        np.mean(np.abs(predicted - observed) < 0.015 + 0.02 * observed) < 0.6
        or np.linalg.norm(trans) > 0.20
        or np.linalg.norm(rot) > 0.35
    ):
        raise lost
    return pose


class Scan:
    def __init__(self, camera, shape, side):
        self.camera = camera
        h, w = shape
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
            w, h, camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2]
        )
        y, x = np.indices(shape, dtype=np.float32)
        self.rays = np.stack(
            (
                (x - camera[0, 2]) / camera[0, 0],
                (y - camera[1, 2]) / camera[1, 1],
                np.ones_like(x),
            ),
            axis=-1,
        ).astype(np.float32)
        self.side = side
        self.resolution = min(180, round(side / 0.003))
        self.voxel = side / self.resolution
        self.volume = None
        self.pose = np.eye(4)
        self.previous = None
        self.count = 0
        self.center = None

    def crop(self, depth, pose, center):
        points = self.rays * depth[..., None]
        world = (points - pose[:3, 3].astype("f")) @ pose[:3, :3].astype("f")
        inside = (np.abs(world - center) < self.side / 2).all(axis=2)
        return np.where(inside, depth, 0)

    def add(self, rgb, depth):
        current = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), depth)
        if self.previous is None:
            distance = center_distance(depth)
            if not distance:
                raise TrackingError(
                    "中央の距離を取得できません。対象物との距離を調整してください"
                )
            h, w = depth.shape
            center = self.rays[h // 2, w // 2] * distance
            pose = np.eye(4)
        else:
            delta = estimate_pose(self.previous, current, self.camera)
            if (
                np.linalg.norm(delta[:3, 3]) < 0.004
                and np.trace(delta[:3, :3]) > 2.99995
            ):
                return False
            pose = delta @ self.pose
            center = self.center

        cropped = self.crop(depth, pose, center)
        if np.count_nonzero(cropped) < 500:
            raise TrackingError("対象が範囲外です。直前の位置に戻してください")
        frame = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(cropped.astype("f")),
            depth_scale=1.0,
            depth_trunc=4.0,
            convert_rgb_to_intensity=False,
        )
        if self.volume is None:
            integration = o3d.pipelines.integration
            self.volume = integration.UniformTSDFVolume(
                self.side,
                self.resolution,
                4 * self.voxel,
                integration.TSDFVolumeColorType.RGB8,
                origin=center.astype(float) - self.side / 2,
            )
        self.volume.integrate(frame, self.intrinsic, pose)
        self.previous, self.pose, self.center = current, pose, center
        self.count += 1
        return True

    def points(self):
        cloud = self.volume.extract_point_cloud()
        return np.asarray(cloud.points) - self.center, (
            np.asarray(cloud.colors) * 255
        ).astype("uint8")

    def mesh(self, remove_plane=False):
        mesh = self.volume.extract_triangle_mesh()
        if not len(mesh.triangles):
            raise ValueError("面を生成できません。対象を近くから撮影してください")
        mesh.translate(-self.center)
        if remove_plane:
            cloud = o3d.geometry.PointCloud(mesh.vertices)
            plane, ids = cloud.segment_plane(2 * self.voxel, 3, 300)
            # Preserve the target surface passing through the initial crosshair.
            if len(ids) > 0.1 * len(mesh.vertices) and abs(plane[3]) > 4 * self.voxel:
                mesh.remove_vertices_by_index(ids)
            else:
                raise ValueError("台や壁を判別できません。平面除去をオフにしてください")
        if not len(mesh.triangles):
            raise ValueError("平面除去後に面が残りません。平面除去をオフにしてください")
        mesh.remove_unreferenced_vertices()
        mesh.rotate(np.diag([1.0, -1.0, -1.0]), center=(0, 0, 0))
        mesh.compute_vertex_normals()
        return mesh


def export(mesh, root=Path("scans")):
    folder = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    colored = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices),
        faces=np.asarray(mesh.triangles),
        vertex_colors=np.clip(np.asarray(mesh.vertex_colors) * 255, 0, 255).astype(
            "uint8"
        ),
        vertex_normals=np.asarray(mesh.vertex_normals),
        process=False,
    )
    for extension in ("obj", "glb"):
        colored.export(folder / f"model.{extension}")
    for extension in ("ply", "stl"):
        path = folder / f"model.{extension}"
        model = (
            deepcopy(mesh).scale(1000, center=(0, 0, 0)) if extension == "stl" else mesh
        )
        if not o3d.io.write_triangle_mesh(str(path), model, write_triangle_uvs=False):
            raise OSError(f"{path} の保存に失敗しました")
    return folder
