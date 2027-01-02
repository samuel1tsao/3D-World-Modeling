"""Consume assembled sensor frames in order and publish one nuScenes recording."""
import asyncio
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

from world_model.adapters import SensorFrame
from world_model.geometry.transforms import transform_points
from world_model.pipeline.frame_bus import FrameSubscription
from .recording_library import RECORDING_VERSION, create_recording_directory


CHANNELS = {"camera": "CAM_FRONT", "radar": "RADAR_FRONT", "lidar": "LIDAR_TOP"}


class RecordingConsumer:
    """The pipeline drains the queue. Only the session owner can publish a successful run."""

    def __init__(self, recording_root: Path, *, scene_name: str = "recording"):
        self.output = create_recording_directory(recording_root)
        self._scene_name = scene_name
        self._scene_token = uuid4().hex
        self._samples: list[dict] = []
        self._frame_ids: set[str] = set()
        self._sensors: dict[str, dict] = {}
        self._captures: dict[str, list[dict]] = {}
        self._calibrations: list[dict] = []
        self._poses: list[dict] = []
        self._closed = False

    async def run(self, subscription: FrameSubscription) -> None:
        """Wait for each background write before taking the next frame."""
        try:
            async for frame in subscription:
                await asyncio.to_thread(self.write_sensor_frame, frame)
            if subscription.failed:
                raise BufferError("Recorder queue overflow. Recording is incomplete.")
        except (Exception, asyncio.CancelledError):
            self._closed = True
            raise

    def write_sensor_frame(self, frame: SensorFrame) -> None:
        if self._closed:
            raise RuntimeError("Recording is closed")
        check = {"sample_token": frame.frame_id, "timestamp_us": int(frame.reference_timestamp_us)}
        try:
            self._write_sample(frame)
            check["status"] = "accepted"
        except Exception as exc:
            self._closed = True
            check.update(status="failed", error=str(exc))
            raise
        finally:
            with (self.output / "validation.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(check) + "\n")

    def _write_sample(self, frame: SensorFrame) -> None:
        if frame.frame_id in self._frame_ids:
            raise ValueError(f"Duplicate frame {frame.frame_id}")
        if self._samples and frame.reference_timestamp_us <= self._samples[-1]["timestamp"]:
            raise ValueError("Frame timestamps must increase")

        # A measured empty cloud has a timestamp. A missing channel has none.
        timestamps = frame.capture_timestamps_us
        if "camera" not in timestamps or timestamps.keys() - CHANNELS.keys():
            raise ValueError(f"Unexpected capture channels: {list(timestamps)}")
        for name, points, raw, extra in (
            ("lidar", frame.lidar_points_xyz_m, frame.raw_lidar_points_xyz_m, frame.lidar_intensity),
            ("radar", frame.radar_points_xyz_m, frame.raw_radar_points_xyz_m, frame.radar_velocity_xyz_mps),
        ):
            if name not in timestamps and (len(points) or raw is not None or extra is not None):
                raise ValueError(f"Missing {name} capture timestamp")

        for name, timestamp in timestamps.items():
            self._write_channel(frame, name, int(timestamp))
        self._samples.append({
            "token": frame.frame_id, "timestamp": int(frame.reference_timestamp_us), "scene_token": self._scene_token,
        })
        self._frame_ids.add(frame.frame_id)

    def _write_channel(self, frame: SensorFrame, name: str, timestamp: int) -> None:
        channel = CHANNELS[name]
        if name not in self._sensors:
            (self.output / "samples" / channel).mkdir(parents=True)
            self._sensors[name] = {"token": uuid4().hex, "channel": channel, "modality": name}
            self._captures[name] = []

        calibration_id, pose_id = uuid4().hex, uuid4().hex
        row = {
            "token": uuid4().hex, "sample_token": frame.frame_id, "timestamp": timestamp,
            "ego_pose_token": pose_id, "calibrated_sensor_token": calibration_id,
            "is_key_frame": True, "height": 0, "width": 0,
        }
        transform = (frame.sensor_to_rig or {}).get(name)
        if name == "camera":
            image = frame.camera_image
            extension = "jpg" if image.encoding == "jpeg" else "png"
            payload = image.data
            row.update(height=image.height, width=image.width)
            if transform is None:
                transform = np.linalg.inv(frame.rig_to_camera)
        else:
            # Without a mounting transform, only rig-space points are unambiguous.
            if transform is None:
                raw = frame.raw_lidar_points_xyz_m if name == "lidar" else frame.raw_radar_points_xyz_m
                rig = frame.lidar_points_xyz_m if name == "lidar" else frame.radar_points_xyz_m
                if raw is not None and not np.array_equal(raw, rig):
                    raise ValueError(f"Missing {name} sensor-to-rig transform")
                transform = np.eye(4)
            if name == "lidar":
                extension = "bin"
                payload = encode_lidar(frame, transform)
                row["has_intensity"] = frame.lidar_intensity is not None
            else:
                extension = "pcd"
                payload = encode_radar(frame, transform, row)

        filename = f"samples/{channel}/{len(self._samples):06d}.{extension}"
        (self.output / filename).write_bytes(payload)
        row.update(filename=filename, fileformat=extension)
        self._captures[name].append(row)
        # Frame transforms already align each sensor to the camera-time rig.
        # Retain the matrix alongside the standard quaternion to avoid rounding on replay.
        self._calibrations.append({
            "token": calibration_id, "sensor_token": self._sensors[name]["token"],
            "translation": transform[:3, 3].tolist(),
            "rotation": Quaternion(matrix=transform[:3, :3]).elements.tolist(),
            "sensor_to_rig": transform.tolist(), "calibration_version": frame.calibration_version,
            "camera_intrinsic": frame.camera_intrinsics.tolist() if name == "camera" else [],
        })
        self._poses.append({
            "token": pose_id, "timestamp": timestamp, "translation": [0, 0, 0], "rotation": [1, 0, 0, 0],
        })

    def finish(self) -> None:
        """Link each sensor independently, then make the completed run visible to replay."""
        if self._closed:
            raise RuntimeError("Recording is closed")
        self._closed = True
        samples = self._samples
        if not samples:
            raise ValueError("No frames recorded")
        link_sequence(samples)
        captures = []
        for rows in self._captures.values():
            link_sequence(rows)
            captures.extend(rows)
        log_token = uuid4().hex
        # The nuScenes loader requires a map entry and a mask file when frames have no map.
        map_filename = "maps/blank.png"
        (self.output / "maps").mkdir()
        Image.new("L", (1, 1)).save(self.output / map_filename)
        publish_recording_tables(self.output, {
            "scene": [{
                "token": self._scene_token, "name": self._scene_name, "description": "Recorded sensor frames",
                "log_token": log_token, "nbr_samples": len(samples),
                "first_sample_token": samples[0]["token"], "last_sample_token": samples[-1]["token"],
            }],
            "log": [{"token": log_token, "logfile": self.output.name, "location": "", "vehicle": "", "date_captured": ""}],
            "map": [{"token": uuid4().hex, "filename": map_filename, "category": "semantic_prior", "log_tokens": [log_token]}],
            "sample": samples, "sample_data": captures,
            "calibrated_sensor": self._calibrations, "ego_pose": self._poses,
            "sensor": list(self._sensors.values()),
            "category": [], "attribute": [], "visibility": [], "instance": [], "sample_annotation": [],
        })


def encode_lidar(frame: SensorFrame, sensor_to_rig: np.ndarray) -> bytes:
    """nuScenes stores XYZ, intensity and ring as five float32 values per return."""
    points = frame.raw_lidar_points_xyz_m
    if points is None:
        points = transform_points(frame.lidar_points_xyz_m, np.linalg.inv(sensor_to_rig))
    data = np.zeros((len(points), 5), dtype="<f4")
    data[:, :3] = points
    if frame.lidar_intensity is not None:
        if frame.lidar_intensity.shape != (len(points),):
            raise ValueError("Expected one intensity per LiDAR point")
        data[:, 3] = frame.lidar_intensity
    return data.tobytes()


def encode_radar(frame: SensorFrame, sensor_to_rig: np.ndarray, row: dict) -> bytes:
    """Encode the 18-field binary PCD layout read by the nuScenes devkit."""
    points = frame.raw_radar_points_xyz_m
    if points is None:
        points = transform_points(frame.radar_points_xyz_m, np.linalg.inv(sensor_to_rig))
    count = max(1, len(points))
    header = (
        "# .PCD v0.7\nVERSION 0.7\n"
        "FIELDS x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state "
        "x_rms y_rms invalid_state pdh0 vx_rms vy_rms\n"
        "SIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1\n"
        "TYPE F F F I I F F F F F I I I I I I I I\n"
        "COUNT 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\n"
        f"WIDTH {count}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {count}\nDATA binary\n"
    )
    data = np.zeros(count, dtype=[
        ("xyz", "<f4", 3), ("dyn_prop", "i1"), ("id", "<i2"), ("rcs", "<f4"),
        ("velocity", "<f4", 2), ("compensated", "<f4", 2), ("quality", "i1"),
        ("ambiguity", "i1"), ("flags", "i1", 6),
    ])
    data["dyn_prop"] = 4  # Unknown motion.
    data["ambiguity"] = 3  # Keep these already-selected returns through the devkit filter.
    if len(points):
        data["xyz"] = points
    else:
        data["xyz"] = np.nan  # nuScenes sentinel for a measured empty radar cloud.
    velocity = frame.radar_velocity_xyz_mps
    row["has_velocity"] = velocity is not None
    if velocity is not None:
        if velocity.shape != points.shape:
            raise ValueError("Expected one velocity vector per radar point")
        local = velocity @ sensor_to_rig[:3, :3]
        data["compensated"][:len(points)] = local[:, :2]
        # PCD only has planar velocity. Preserve any vertical component in the sample metadata.
        # Rotating planar velocities back into sensor space introduces roundoff near zero.
        if np.any(np.abs(local[:, 2]) > 1e-12):
            row["velocity_z_mps"] = local[:, 2].tolist()
    # The devkit expects a trailing byte after the last binary field.
    return header.encode("ascii") + data.tobytes() + b"\n"


def link_sequence(records: list[dict]) -> None:
    """Rebuild links so a shorter recording never points outside itself."""
    for index, record in enumerate(records):
        record["prev"] = records[index - 1]["token"] if index else ""
        record["next"] = records[index + 1]["token"] if index + 1 < len(records) else ""


def publish_recording_tables(output: Path, tables: dict[str, list[dict]]) -> None:
    """Expose the version directory to replay only after every table is written."""
    staging = output / ".incomplete"
    staging.mkdir()
    for name, rows in tables.items():
        (staging / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    staging.rename(output / RECORDING_VERSION)
