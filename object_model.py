"""A scaled visual hull from two orthogonal silhouettes."""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


def half_span(surface, span):
    # Mirror the observed relief about the mid-plane to approximate unseen surfaces.
    baseline = np.percentile(surface[surface > 0], 2)
    relief = np.maximum(0, surface - baseline - 0.002)
    return np.clip(0.5 - relief / span, 0.025, 0.5)


def reconstruct(front, side, dimensions, *, shared_axis=1):
    if shared_axis == 0:
        # The side shows an end along the front's width. Restore the original axes.
        mesh = reconstruct(np.rot90(front), side, dimensions[[2, 1, 0]])
        return mesh.apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 0, 1])
        )
    # Volume axes: down, horizontal, depth. Center the silhouettes independently.
    volume = (front[:, :, None] != 0) & (side[:, None, :] != 0)
    if volume.sum() < 100:
        raise ValueError("輪郭の重なる部分が不足しています")
    radius = np.abs(np.linspace(-0.5, 0.5, front.shape[1]))
    volume &= radius[None, None, :] <= half_span(front, dimensions[1])[:, :, None]
    volume &= radius[None, :, None] <= half_span(side, dimensions[0])[:, None, :]
    field = gaussian_filter(np.pad(volume.astype("f"), 3), 1.25)
    if field.max() <= 0.5:
        raise ValueError("輪郭が細すぎます")
    vertices, faces, _, _ = marching_cubes(
        field, 0.5, step_size=2, allow_degenerate=False
    )
    vertices = vertices[:, [1, 0, 2]]
    vertices[:, 1] *= -1
    vertices -= vertices.min(axis=0)
    extents = np.ptp(vertices, axis=0)
    if np.any(extents == 0):
        raise ValueError("立体を生成できません")
    vertices = (vertices / extents - 0.5) * dimensions[[0, 2, 1]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def save_model(mesh, root, *, folder=None):
    path = folder or Path(root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True, exist_ok=folder is not None)
    mesh.export(path / "model.glb")
    mesh.export(path / "model.obj")
    mesh.copy().apply_scale(1000).export(path / "model.stl")
    return path


def preview(mesh, yaw):
    # Orthographic shaded preview, y up, camera looking along -z.
    transform = trimesh.transformations.euler_matrix(0.32, yaw, 0, axes="rxyz")[:3, :3]
    xyz = mesh.vertices @ transform.T
    normals = mesh.face_normals @ transform.T
    visible = np.flatnonzero(normals[:, 2] > 0)
    faces = mesh.faces[visible]
    order = np.argsort(xyz[faces, 2].mean(axis=1))
    shades = np.clip(normals[visible] @ [-0.35, 0.55, 0.76], 0, 1)
    colors = (
        (np.array([40, 81, 97]) + shades[:, None] * [84, 159, 121]).astype(int).tolist()
    )
    image = np.full((480, 640, 3), (12, 22, 35), np.uint8)
    xy = np.rint(
        xyz[:, :2] * [1, -1] * 422 / np.linalg.norm(mesh.extents) + [320, 240]
    ).astype("i")
    triangles = xy[faces]
    for i in order:
        cv2.fillConvexPoly(image, triangles[i], colors[i])
    return image
