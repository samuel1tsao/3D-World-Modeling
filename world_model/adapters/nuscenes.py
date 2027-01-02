"""Convert nuScenes sensor frames and annotations to the shared 3D model."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from world_model import Camera, PointCloud, Scene
from world_model.geometry.transforms import camera_pose_in_rig

from .sensor_frames import (
    FrameAnnotations,
    SensorFrame,
    read_sensor_frame,
    scene_frame_count,
)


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

    pose = camera_pose_in_rig(frame)

    # Derive the view cone's horizontal FOV and aspect ratio from image size and focal lengths.
    height, width = frame.camera_image.height, frame.camera_image.width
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

    ground_truth = None
    if annotations is not None and annotations.objects is not None:
        ground_truth = annotations.boxes()
        if max_range_m is not None:
            ground_truth = tuple(box for box in ground_truth
                                 if np.linalg.norm(box.corners_m.mean(axis=0)[:2]) <= max_range_m)

    lidar = PointCloud(frame.lidar_points_xyz_m, label="LiDAR returns", sensor="lidar")
    radar = PointCloud(frame.radar_points_xyz_m, label="Radar detections", sensor="radar")
    if max_range_m is not None:
        lidar = lidar.within_range(max_range_m)
        radar = radar.within_range(max_range_m)
    if lidar_stride > 1:
        lidar = PointCloud(lidar.xyz_m[::lidar_stride], label=lidar.label, sensor="lidar")

    return Scene(
        frame_id=frame.frame_id,
        ground_truth_boxes=ground_truth,
        points=(lidar, radar),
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
            "Run the setup cell in notebooks/sensor_frame_exploration.ipynb or set WORLD_MODEL_NUSCENES_ROOT."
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
    annotations = frame.annotations if include_annotations else None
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
