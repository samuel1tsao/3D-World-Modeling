"""Convert nuScenes sensor frames and annotations to the shared 3D model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from world_model import Box3D, Camera, PointCloud, Pose, Scene

if TYPE_CHECKING:
    from sensor_frames import FrameAnnotations, SensorFrame


def scene_from_sensor_frame(
    frame: SensorFrame, annotations: FrameAnnotations | None = None,
) -> Scene:
    """Convert a nuScenes sensor frame (and optional ground-truth annotations) into a Scene."""
    if annotations is not None and frame.frame_id != annotations.frame_id:
        raise ValueError("Sensor frame and annotations have different frame IDs")

    # Flip rig->camera into camera->rig so its columns sit directly in the car/rig frame.
    # In nuScenes camera coordinates: +X is right, +Y is down, +Z is forward out of the lens.
    camera_to_rig = np.linalg.inv(frame.rig_to_camera)
    camera_position = camera_to_rig[:3, 3]
    camera_forward = camera_to_rig[:3, 2]
    camera_up = -camera_to_rig[:3, 1]  # negate +Y (down) to get camera up
    pose = Pose(position_m=camera_position, direction=camera_forward, up=camera_up)

    # Derive the view cone's horizontal FOV and aspect ratio from image size and focal lengths.
    height, width = frame.image_rgb.shape[:2]
    focal_x = frame.camera_intrinsics[0, 0]
    focal_y = frame.camera_intrinsics[1, 1]
    horizontal_fov_deg = float(np.degrees(2 * np.arctan(width / (2 * focal_x))))
    aspect_ratio = (width / focal_x) / (height / focal_y)

    camera = Camera(
        pose,
        horizontal_fov_deg=horizontal_fov_deg,
        aspect_ratio=aspect_ratio,
        label="Front camera",
    )

    # Ground-truth 3D boxes are optional (empty when viewing raw sensor data only).
    objects = (annotations.objects or ()) if annotations is not None else ()
    boxes = tuple(Box3D(obj.rig_corners_m, label=obj.category) for obj in objects)
    points = (
        PointCloud(frame.lidar_points_xyz_m, label="LiDAR returns"),
        PointCloud(frame.radar_points_xyz_m, label="Radar detections"),
    )

    return Scene(boxes=boxes, points=points, cameras=(camera,), title=frame.frame_id)
