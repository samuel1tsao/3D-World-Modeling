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
    """Build a scene in the reference rig frame of the captured camera image."""
    if annotations is not None and frame.frame_id != annotations.frame_id:
        raise ValueError("Sensor frame and annotations have different frame IDs")

    camera_to_rig = np.linalg.inv(frame.rig_to_camera)
    pose = Pose(camera_to_rig[:3, 3], camera_to_rig[:3, 2], -camera_to_rig[:3, 1])
    height, width = frame.image_rgb.shape[:2]
    focal_x, focal_y = frame.camera_intrinsics[[0, 1], [0, 1]]
    camera = Camera(
        pose,
        horizontal_fov_deg=float(np.degrees(2 * np.arctan(width / (2 * focal_x)))),
        aspect_ratio=(width / focal_x) / (height / focal_y),
        label="Front camera",
    )
    objects = annotations.objects if annotations is not None else None
    return Scene(
        boxes=tuple(Box3D(obj.rig_corners_m, label=obj.category) for obj in objects or ()),
        points=(
            PointCloud(frame.lidar_points_xyz_m, label="LiDAR returns"),
            PointCloud(frame.radar_points_xyz_m, label="Radar detections"),
        ),
        cameras=(camera,),
        title=frame.frame_id,
    )
