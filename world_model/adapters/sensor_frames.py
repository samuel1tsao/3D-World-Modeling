"""Read nuScenes into rig-frame data and inspect it without a dataset handle."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
from nuscenes.utils.data_classes import Box, LidarPointCloud, RadarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion

from world_model import Box3D
from world_model.sensors.camera_image import CameraImage
from world_model.geometry.transforms import project_points, transform_points


@dataclass
class SensorFrame:
    """Points are in rig coordinates unless prefixed with raw_ (sensor coordinates)."""

    frame_id: str
    reference_timestamp_us: int
    camera_image: CameraImage
    capture_timestamps_us: dict[str, int]
    camera_intrinsics: np.ndarray
    rig_to_camera: np.ndarray
    radar_points_xyz_m: np.ndarray
    lidar_points_xyz_m: np.ndarray
    lidar_intensity: np.ndarray | None = None
    radar_velocity_xyz_mps: np.ndarray | None = None
    sensor_to_rig: dict[str, np.ndarray] | None = None
    calibration_version: str | None = None
    raw_radar_points_xyz_m: np.ndarray | None = None
    raw_lidar_points_xyz_m: np.ndarray | None = None
    annotations: FrameAnnotations | None = None

    @property
    def image_rgb(self) -> np.ndarray:
        """Decode on each access for callers that expect RGB pixels."""
        return self.camera_image.decode_rgb()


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

    def boxes(self) -> tuple[Box3D, ...]:
        return tuple(Box3D(obj.rig_corners_m, label=obj.category) for obj in self.objects or ())


def resolve_scene(dataset, scene):
    """Resolve a nuScenes scene record from its name or token."""
    scene_record = next(
        (record for record in dataset.scene if scene in (record["name"], record["token"])),
        None,
    )
    if scene_record is None:
        raise KeyError(f"Unknown scene {scene!r}")
    return scene_record


def scene_frame_count(dataset, scene) -> int:
    """Return the number of annotated keyframes in a nuScenes scene."""
    return int(resolve_scene(dataset, scene)["nbr_samples"])


def resolve_sample(dataset, scene, frame):
    """Resolve a scene name or token and a zero-based keyframe index or token."""
    scene_record = resolve_scene(dataset, scene)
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
    # Locally recorded calibrations include the original camera-time transform.
    if "sensor_to_rig" in record:
        return np.asarray(record["sensor_to_rig"])
    return transform_matrix(record["translation"], Quaternion(record["rotation"]))


def read_sensor_frame(dataset, scene, frame):
    sample = resolve_sample(dataset, scene, frame)
    camera = sensor_record(dataset, sample, "CAM_FRONT")
    radar = sensor_record(dataset, sample, "RADAR_FRONT") if "RADAR_FRONT" in sample["data"] else None
    lidar = sensor_record(dataset, sample, "LIDAR_TOP") if "LIDAR_TOP" in sample["data"] else None
    camera_calibration = dataset.get("calibrated_sensor", camera["calibrated_sensor_token"])
    # Use where the car was when the photo was taken as the reference for all sensors.
    global_to_rig = np.linalg.inv(record_transform(dataset.get("ego_pose", camera["ego_pose_token"])))

    radar_points = lidar_points = None
    if radar is not None:
        radar_points = RadarPointCloud.from_file(dataset.get_sample_data_path(radar["token"])).points
    if lidar is not None:
        lidar_points = LidarPointCloud.from_file(dataset.get_sample_data_path(lidar["token"])).points

    timestamps = {"camera": camera["timestamp"]}
    sensor_to_rig = {"camera": record_transform(camera_calibration)}
    for name, record in (("radar", radar), ("lidar", lidar)):
        if record is None:
            continue
        timestamps[name] = record["timestamp"]
        # Account for where the car was when each sensor recorded its points.
        sensor_to_ego = record_transform(dataset.get("calibrated_sensor", record["calibrated_sensor_token"]))
        ego_to_global = record_transform(dataset.get("ego_pose", record["ego_pose_token"]))
        sensor_to_rig[name] = global_to_rig @ ego_to_global @ sensor_to_ego

    # The radar speeds already account for the car's movement and cover two directions.
    radar_velocity = None
    if radar_points is not None and radar.get("has_velocity", True):
        vertical = radar.get("velocity_z_mps", np.zeros(radar_points.shape[1]))
        radar_velocity = np.column_stack((radar_points[8:10].T, vertical))
        radar_velocity = radar_velocity @ sensor_to_rig["radar"][:3, :3].T
    image_path = Path(dataset.get_sample_data_path(camera["token"]))
    annotations = read_frame_annotations(dataset, scene, sample["token"])
    return SensorFrame(
        annotations=annotations if annotations.objects is not None else None,
        frame_id=sample["token"],
        reference_timestamp_us=sample["timestamp"],
        camera_image=CameraImage(image_path.read_bytes()),
        capture_timestamps_us=timestamps,
        calibration_version=camera_calibration.get("calibration_version"),
        camera_intrinsics=np.asarray(camera_calibration["camera_intrinsic"]),
        rig_to_camera=np.linalg.inv(sensor_to_rig["camera"]),
        sensor_to_rig=sensor_to_rig,
        raw_radar_points_xyz_m=radar_points[:3].T if radar_points is not None else None,
        raw_lidar_points_xyz_m=lidar_points[:3].T if lidar_points is not None else None,
        radar_points_xyz_m=(
            transform_points(radar_points[:3].T, sensor_to_rig["radar"])
            if radar_points is not None else np.empty((0, 3))
        ),
        lidar_points_xyz_m=(
            transform_points(lidar_points[:3].T, sensor_to_rig["lidar"])
            if lidar_points is not None else np.empty((0, 3))
        ),
        lidar_intensity=lidar_points[3] if lidar_points is not None and lidar.get("has_intensity", True) else None,
        radar_velocity_xyz_mps=radar_velocity,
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
