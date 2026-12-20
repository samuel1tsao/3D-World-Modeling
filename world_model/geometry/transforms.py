"""Full-resolution coordinate conversions shared by sensor readers, scenes and models."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .pose import Pose

if TYPE_CHECKING:
    from world_model.adapters.sensor_frames import SensorFrame


def transform_points(points_xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Rotate points and add the translation from a 4x4 rigid transform."""
    return points_xyz @ transform[:3, :3].T + transform[:3, 3]


def camera_pose_in_rig(frame: SensorFrame) -> Pose:
    # Flip rig->camera into camera->rig so its columns sit directly in the car/rig frame.
    # In nuScenes camera coordinates: +X is right, +Y is down, +Z is forward out of the lens.
    camera_to_rig = np.linalg.inv(frame.rig_to_camera)
    camera_position = camera_to_rig[:3, 3]
    camera_forward = camera_to_rig[:3, 2]
    camera_up = -camera_to_rig[:3, 1]  # negate +Y (down) to get camera up
    return Pose(position_m=camera_position, direction=camera_forward, up=camera_up)


def project_points(points_xyz_m: np.ndarray, frame: SensorFrame) -> tuple[np.ndarray, np.ndarray]:
    # Find where each 3D point would appear in the photo.
    camera_points = transform_points(points_xyz_m, frame.rig_to_camera)
    depth_m = camera_points[:, 2]
    homogeneous_pixels = camera_points @ frame.camera_intrinsics.T
    pixels = np.full((len(depth_m), 2), np.nan)
    visible = depth_m > 0.1
    pixels[visible] = homogeneous_pixels[visible, :2] / depth_m[visible, None]
    return pixels, depth_m
