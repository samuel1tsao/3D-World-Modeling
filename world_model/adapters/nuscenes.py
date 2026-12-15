"""Convert nuScenes sensor frames and annotations to the shared 3D model."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from world_model import Box3D, Camera, PointCloud, Pose, Scene

from .sensor_frames import (
    FrameAnnotations,
    SensorFrame,
    read_frame_annotations,
    read_sensor_frame,
    scene_frame_count,
)


def _filter_points_by_range(points_xyz_m: np.ndarray, max_range_m: float | None) -> np.ndarray:
    if max_range_m is None or len(points_xyz_m) == 0:
        return points_xyz_m
    distances_m = np.linalg.norm(points_xyz_m[:, :2], axis=1)
    return points_xyz_m[distances_m <= max_range_m]


def scene_from_sensor_frame(
    frame: SensorFrame,
    annotations: FrameAnnotations | None = None,
    *,
    max_range_m: float | None = None,
    lidar_stride: int = 1,
    title: str | None = None,
) -> Scene:
    """Convert a nuScenes sensor frame (and optional ground-truth annotations) into a Scene."""
    if annotations is not None and frame.frame_id != annotations.frame_id:
        raise ValueError("Sensor frame and annotations have different frame IDs")
    if lidar_stride < 1:
        raise ValueError("lidar_stride must be at least 1")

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
    if max_range_m is not None:
        objects = tuple(
            obj for obj in objects if np.linalg.norm(obj.rig_position_m[:2]) <= max_range_m
        )
    boxes = tuple(Box3D(obj.rig_corners_m, label=obj.category) for obj in objects)

    lidar_xyz = _filter_points_by_range(frame.lidar_points_xyz_m, max_range_m)[::lidar_stride]
    radar_xyz = _filter_points_by_range(frame.radar_points_xyz_m, max_range_m)
    points = (
        PointCloud(lidar_xyz, label="LiDAR returns"),
        PointCloud(radar_xyz, label="Radar detections"),
    )

    return Scene(
        boxes=boxes,
        points=points,
        cameras=(camera,),
        title=title or frame.frame_id,
    )


def load_nuscenes_dataset(data_root: str | Path = "data/nuscenes", version: str = "v1.0-mini"):
    """Open a local nuScenes dataset handle."""
    from nuscenes.nuscenes import NuScenes

    root = Path(data_root).resolve()
    if not (root / version / "sample.json").is_file():
        raise FileNotFoundError(
            f"nuScenes {version!r} not found at {root}. "
            "Run the setup cell in notebooks/sensor_frame_exploration.ipynb or pass --data-root."
        )
    return NuScenes(version=version, dataroot=str(root), verbose=False)


def load_nuscenes_frame(
    dataset,
    scene_name: str,
    frame_index: int,
    *,
    include_annotations: bool = True,
    max_range_m: float | None = None,
    lidar_stride: int = 1,
) -> Scene:
    """Read one nuScenes keyframe (and optional annotations) and adapt it into a Scene."""
    total = scene_frame_count(dataset, scene_name)
    frame = read_sensor_frame(dataset, scene_name, frame_index)
    annotations = read_frame_annotations(dataset, scene_name, frame_index) if include_annotations else None
    title = f"{scene_name}  |  frame {frame_index + 1}/{total}  ({frame.frame_id[:8]})"
    return scene_from_sensor_frame(
        frame,
        annotations,
        max_range_m=max_range_m,
        lidar_stride=lidar_stride,
        title=title,
    )


def iter_nuscenes_scene(
    dataset,
    scene_name: str,
    *,
    include_annotations: bool = True,
    max_range_m: float | None = None,
    lidar_stride: int = 1,
) -> Iterator[Scene]:
    """Yield a 3D Scene for every keyframe in a nuScenes recording."""
    total = scene_frame_count(dataset, scene_name)
    for frame_index in range(total):
        yield load_nuscenes_frame(
            dataset,
            scene_name,
            frame_index,
            include_annotations=include_annotations,
            max_range_m=max_range_m,
            lidar_stride=lidar_stride,
        )
