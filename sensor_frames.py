"""Read nuScenes into rig-frame data and inspect it without a dataset handle."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import matplotlib.pyplot as plt
import numpy as np
from nuscenes.utils.data_classes import Box, LidarPointCloud, RadarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from PIL import Image
from pyquaternion import Quaternion


@dataclass
class SensorFrame:
    frame_id: str
    reference_timestamp_us: int
    image_rgb: np.ndarray
    capture_timestamps_us: dict[str, int]
    camera_intrinsics: np.ndarray
    rig_to_camera: np.ndarray
    radar_points_xyz_m: np.ndarray
    lidar_points_xyz_m: np.ndarray
    lidar_intensity: np.ndarray | None = None
    radar_velocity_xyz_mps: np.ndarray | None = None


@dataclass
class ObjectAnnotation:
    category: str
    instance_token: str
    global_position_m: np.ndarray
    rig_position_m: np.ndarray
    size_width_length_height_m: np.ndarray
    rig_orientation_wxyz: np.ndarray
    rig_corners_m: np.ndarray
    camera_distance_m: float


@dataclass
class FrameAnnotations:
    frame_id: str
    objects: list[ObjectAnnotation] | None


def resolve_sample(dataset, scene, frame):
    """Resolve a scene name or token and a zero-based keyframe index or token."""
    scene_record = next(
        (record for record in dataset.scene if scene in (record["name"], record["token"])),
        None,
    )
    if scene_record is None:
        raise KeyError(f"Unknown scene {scene!r}")
    if isinstance(frame, Integral):
        if not 0 <= frame < scene_record["nbr_samples"]:
            raise IndexError(f"Keyframe {frame} is outside scene {scene!r}")
        sample = dataset.get("sample", scene_record["first_sample_token"])
        for _ in range(frame):
            sample = dataset.get("sample", sample["next"])
    else:
        sample = dataset.get("sample", frame)
        if sample["scene_token"] != scene_record["token"]:
            raise ValueError(f"Sample {frame!r} is outside scene {scene!r}")
    return sample


def sensor_record(dataset, sample, channel):
    if channel not in sample["data"]:
        raise KeyError(f"Scene {sample['scene_token']}, sample {sample['token']}: missing {channel}")
    return dataset.get("sample_data", sample["data"][channel])


def record_transform(record):
    return transform_matrix(record["translation"], Quaternion(record["rotation"]))


def transform_points(points_xyz, transform):
    return points_xyz @ transform[:3, :3].T + transform[:3, 3]


def read_sensor_frame(dataset, scene, frame):
    sample = resolve_sample(dataset, scene, frame)
    camera = sensor_record(dataset, sample, "CAM_FRONT")
    radar = sensor_record(dataset, sample, "RADAR_FRONT")
    lidar = sensor_record(dataset, sample, "LIDAR_TOP")
    camera_calibration = dataset.get("calibrated_sensor", camera["calibrated_sensor_token"])
    # Use where the car was when the photo was taken as the reference for all sensors.
    global_to_rig = np.linalg.inv(record_transform(dataset.get("ego_pose", camera["ego_pose_token"])))

    radar_points = RadarPointCloud.from_file(dataset.get_sample_data_path(radar["token"])).points
    lidar_points = LidarPointCloud.from_file(dataset.get_sample_data_path(lidar["token"])).points
    sensor_to_rig = {}
    for name, record in (("radar", radar), ("lidar", lidar)):
        # Account for where the car was when each sensor recorded its points.
        sensor_to_ego = record_transform(dataset.get("calibrated_sensor", record["calibrated_sensor_token"]))
        ego_to_global = record_transform(dataset.get("ego_pose", record["ego_pose_token"]))
        sensor_to_rig[name] = global_to_rig @ ego_to_global @ sensor_to_ego

    # The radar speeds already account for the car's movement and cover two directions.
    radar_velocity = np.column_stack((radar_points[8:10].T, np.zeros(radar_points.shape[1])))
    with Image.open(dataset.get_sample_data_path(camera["token"])) as image:
        image_rgb = np.asarray(image.convert("RGB"))
    return SensorFrame(
        frame_id=sample["token"],
        reference_timestamp_us=sample["timestamp"],
        image_rgb=image_rgb,
        capture_timestamps_us={"camera": camera["timestamp"], "radar": radar["timestamp"], "lidar": lidar["timestamp"]},
        camera_intrinsics=np.asarray(camera_calibration["camera_intrinsic"]),
        rig_to_camera=np.linalg.inv(record_transform(camera_calibration)),
        radar_points_xyz_m=transform_points(radar_points[:3].T, sensor_to_rig["radar"]),
        lidar_points_xyz_m=transform_points(lidar_points[:3].T, sensor_to_rig["lidar"]),
        lidar_intensity=lidar_points[3],
        radar_velocity_xyz_mps=radar_velocity @ sensor_to_rig["radar"][:3, :3].T,
    )


def read_frame_annotations(dataset, scene, frame):
    sample = resolve_sample(dataset, scene, frame)
    if dataset.version == "v1.0-test" or "anns" not in sample:
        return FrameAnnotations(sample["token"], None)

    camera = sensor_record(dataset, sample, "CAM_FRONT")
    camera_calibration = dataset.get("calibrated_sensor", camera["calibrated_sensor_token"])
    rig_pose = dataset.get("ego_pose", camera["ego_pose_token"])
    global_to_rig = np.linalg.inv(record_transform(rig_pose))
    global_to_rig_rotation = Quaternion(rig_pose["rotation"]).inverse
    camera_origin_m = np.asarray(camera_calibration["translation"])

    objects = []
    for annotation_token in sample["anns"]:
        annotation = dataset.get("sample_annotation", annotation_token)
        global_position_m = np.asarray(annotation["translation"])
        rig_position_m = transform_points(global_position_m, global_to_rig)
        rig_orientation = global_to_rig_rotation * Quaternion(annotation["rotation"])
        size_m = np.asarray(annotation["size"])
        box = Box(rig_position_m, size_m, rig_orientation)
        objects.append(ObjectAnnotation(
            category=annotation["category_name"],
            instance_token=annotation["instance_token"],
            global_position_m=global_position_m,
            rig_position_m=rig_position_m,
            size_width_length_height_m=size_m,
            rig_orientation_wxyz=rig_orientation.elements,
            rig_corners_m=box.corners().T,
            camera_distance_m=float(np.linalg.norm(rig_position_m - camera_origin_m)),
        ))
    return FrameAnnotations(sample["token"], objects)


def project_points(points_xyz_m, frame):
    # Find where each 3D point would appear in the photo.
    camera_points = transform_points(points_xyz_m, frame.rig_to_camera)
    depth_m = camera_points[:, 2]
    homogeneous_pixels = camera_points @ frame.camera_intrinsics.T
    pixels = np.full((len(depth_m), 2), np.nan)
    visible = depth_m > 0.1
    pixels[visible] = homogeneous_pixels[visible, :2] / depth_m[visible, None]
    return pixels, depth_m


def display_sensor_frame(frame):
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    image_axis, radar_axis, lidar_axis, rig_axis = axes.flat
    for axis in (image_axis, radar_axis, lidar_axis):
        axis.imshow(frame.image_rgb)
        axis.set_axis_off()
    image_axis.set_title("Camera")
    height, width = frame.image_rgb.shape[:2]

    for name, points, axis, color in (
        ("radar", frame.radar_points_xyz_m, radar_axis, "tab:orange"),
        ("lidar", frame.lidar_points_xyz_m, lidar_axis, "tab:blue"),
    ):
        pixels, depth_m = project_points(points, frame)
        pixel_x, pixel_y = pixels.T
        inside = (0 <= pixel_x) & (pixel_x < width) & (0 <= pixel_y) & (pixel_y < height)
        overlay = axis.scatter(pixel_x[inside], pixel_y[inside], c=depth_m[inside], s=5, cmap="viridis")
        if inside.any():
            figure.colorbar(overlay, ax=axis, label="Camera depth (m)")
        offset_us = frame.capture_timestamps_us[name] - frame.capture_timestamps_us["camera"]
        axis.set_title(f"{name.title()} ({offset_us / 1000:+.1f} ms)")
        rig_axis.scatter(points[:, 0], points[:, 1], s=2, color=color, label=name)
    rig_axis.set(title="Top-down sensor points", xlabel="Rig X (m)", ylabel="Rig Y (m)", aspect="equal")
    rig_axis.legend()
    return figure


# Connect the corners around each end of the box, then join the two ends.
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
             (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def display_frame_annotations(annotations, sensor_frame=None):
    if sensor_frame is not None and annotations.frame_id != sensor_frame.frame_id:
        raise ValueError("Sensor frame and annotations have different frame IDs")

    panel_count = 3 if sensor_frame is not None else 2
    table_height = max(6, 0.18 * (len(annotations.objects or []) + 1))
    figure, axes = plt.subplots(
        1, panel_count, figsize=(6 * panel_count, table_height), layout="constrained",
    )
    table_axis, rig_axis = axes[:2]
    table_axis.set_axis_off()
    rig_axis.set(title="Top-down 3D boxes", xlabel="Rig X (m)", ylabel="Rig Y (m)", aspect="equal")
    if sensor_frame is not None:
        camera_axis = axes[2]
        camera_axis.imshow(sensor_frame.image_rgb)
        camera_axis.set_axis_off()
        height, width = sensor_frame.image_rgb.shape[:2]
        camera_axis.set(title="Projected 3D boxes", xlim=(0, width), ylim=(height, 0))

    if not annotations.objects:
        status = "Annotations unavailable" if annotations.objects is None else "No annotated objects"
        table_axis.set_title(status)
        return figure

    rows = []
    for item in annotations.objects:
        global_position = ", ".join(f"{coordinate:.1f}" for coordinate in item.global_position_m)
        rows.append([item.category, f"{item.camera_distance_m:.1f}", global_position])
        for edge in BOX_EDGES:
            segment = item.rig_corners_m[list(edge)]
            rig_axis.plot(segment[:, 0], segment[:, 1], color="tab:blue")
        if sensor_frame is not None:
            pixels, _ = project_points(item.rig_corners_m, sensor_frame)
            inside = (0 <= pixels[:, 0]) & (pixels[:, 0] < width)
            inside &= (0 <= pixels[:, 1]) & (pixels[:, 1] < height)
            for edge in BOX_EDGES:
                segment = pixels[list(edge)]
                if np.isfinite(segment).all():
                    camera_axis.plot(*segment.T, color="cyan", linewidth=1)
            if inside.any():
                camera_axis.text(*pixels[inside][0], f"{item.category} {item.camera_distance_m:.1f} m",
                                 color="white", fontsize=7, clip_on=True)

    table = table_axis.table(
        cellText=rows, colLabels=["Source class", "Range (m)", "Global XYZ (m)"],
        colWidths=[0.47, 0.15, 0.38], loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    return figure
