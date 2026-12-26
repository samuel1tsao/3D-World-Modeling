"""Save assembled webcam frames as a camera-only nuScenes recording."""
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

from world_model.adapters import SensorFrame
from .recorder import create_recording_directory, link_sequence, publish_recording_tables


class WebcamRecorder:
    """Write PNGs in capture order and publish one replayable scene on finish."""

    def __init__(self, recording_root: Path):
        self.output = create_recording_directory(recording_root)
        (self.output / "samples" / "CAM_FRONT").mkdir(parents=True)
        self._tables: dict[str, list[dict]] = {
            "sample": [], "sample_data": [], "calibrated_sensor": [], "ego_pose": [],
        }
        self._frame_ids: set[str] = set()
        self._scene_token = uuid4().hex
        self._camera_token = uuid4().hex
        self._failed = False
        self._finished = False

    def write_sensor_frame(self, frame: SensorFrame) -> None:
        if self._failed or self._finished:
            raise RuntimeError("Recording is closed")
        try:
            samples = self._tables["sample"]
            if frame.frame_id in self._frame_ids:
                raise ValueError(f"Duplicate frame {frame.frame_id}")
            if samples and frame.reference_timestamp_us <= samples[-1]["timestamp"]:
                raise ValueError("Frame timestamps must increase")

            filename = f"samples/CAM_FRONT/{len(samples):06d}.png"
            rows = encode_nuscenes_camera_sample(
                frame, scene_token=self._scene_token, camera_token=self._camera_token, filename=filename,
            )
            Image.fromarray(frame.image_rgb).save(self.output / filename)
            for table, row in rows.items():
                self._tables[table].append(row)
            self._frame_ids.add(frame.frame_id)
        except Exception:
            self._failed = True
            raise

    def finish(self) -> None:
        if self._finished or self._failed:
            raise RuntimeError("Recording is closed")
        samples = self._tables["sample"]
        if not samples:
            raise ValueError("No frames recorded")

        link_sequence(samples)
        link_sequence(self._tables["sample_data"])
        log_token = uuid4().hex
        # The nuScenes loader requires a map entry and a mask file even for a webcam run.
        map_filename = "maps/blank.png"
        (self.output / "maps").mkdir()
        Image.new("L", (1, 1)).save(self.output / map_filename)
        publish_recording_tables(self.output, {
            "scene": [{
                "token": self._scene_token, "name": "webcam", "description": "Webcam capture",
                "log_token": log_token, "nbr_samples": len(samples),
                "first_sample_token": samples[0]["token"], "last_sample_token": samples[-1]["token"],
            }],
            "log": [{"token": log_token, "logfile": self.output.name, "location": "", "vehicle": "", "date_captured": ""}],
            "map": [{"token": uuid4().hex, "filename": map_filename, "category": "semantic_prior", "log_tokens": [log_token]}],
            **self._tables,
            "sensor": [{"token": self._camera_token, "channel": "CAM_FRONT", "modality": "camera"}],
            "category": [], "attribute": [], "visibility": [], "instance": [], "sample_annotation": [],
        })
        self._finished = True


def encode_nuscenes_camera_sample(
    frame: SensorFrame, *, scene_token: str, camera_token: str, filename: str,
) -> dict[str, dict]:
    """Convert one camera-only frame into nuScenes metadata without writing files."""
    if set(frame.capture_timestamps_us) != {"camera"}:
        raise ValueError("Expected a camera-only frame")
    image = frame.image_rgb
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty RGB image with uint8 pixels")

    camera_to_rig = np.linalg.inv(frame.rig_to_camera)
    calibration_token = uuid4().hex
    pose_token = uuid4().hex
    camera_timestamp = int(frame.capture_timestamps_us["camera"])
    return {
        "sample": {
            "token": frame.frame_id, "timestamp": int(frame.reference_timestamp_us), "scene_token": scene_token,
        },
        "sample_data": {
            "token": uuid4().hex, "sample_token": frame.frame_id,
            "ego_pose_token": pose_token, "calibrated_sensor_token": calibration_token,
            "timestamp": camera_timestamp, "filename": filename, "fileformat": "png",
            "is_key_frame": True, "height": image.shape[0], "width": image.shape[1],
        },
        "calibrated_sensor": {
            "token": calibration_token, "sensor_token": camera_token,
            "translation": camera_to_rig[:3, 3].tolist(),
            "rotation": Quaternion(matrix=camera_to_rig[:3, :3]).elements.tolist(),
            "camera_intrinsic": frame.camera_intrinsics.tolist(),
            "calibration_version": frame.calibration_version,
        },
        # Use an identity pose because the webcam supplies no vehicle pose.
        "ego_pose": {
            "token": pose_token, "timestamp": camera_timestamp,
            "translation": [0, 0, 0], "rotation": [1, 0, 0, 0],
        },
    }
