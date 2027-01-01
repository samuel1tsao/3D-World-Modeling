"""Validate a single device capture and take ownership of its buffers."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from world_model.sensors.camera_image import CameraImage

SENSOR_CHANNELS = frozenset({"camera", "radar", "lidar"})


class InvalidSensorReading(ValueError):
    """A rejected capture whose reason can be reported to the source."""


@dataclass(frozen=True)
class SensorReading:
    """A sensor capture with a shared-clock timestamp and mounting transform."""
    channel: str
    timestamp_us: int
    data: CameraImage | np.ndarray
    sensor_to_rig: np.ndarray
    calibration_version: str
    camera_intrinsics: np.ndarray | None = None

    def validated_snapshot(self, last_timestamp_us: int) -> SensorReading:
        """Check the capture before copying buffers the source may reuse."""
        if not isinstance(self.channel, str) or self.channel not in SENSOR_CHANNELS:
            raise InvalidSensorReading("unknown_channel")
        timestamp = self.timestamp_us
        if not isinstance(timestamp, (int, np.integer)) or isinstance(timestamp, bool) or timestamp < 0:
            raise InvalidSensorReading("invalid_timestamp")
        if int(timestamp) <= last_timestamp_us:
            raise InvalidSensorReading("out_of_order")
        if not isinstance(self.calibration_version, str) or not self.calibration_version:
            raise InvalidSensorReading("missing_calibration")
        if not _rigid_transform(self.sensor_to_rig):
            raise InvalidSensorReading("invalid_transform")

        if self.channel == "camera":
            if not _camera_valid(self.data, self.camera_intrinsics):
                raise InvalidSensorReading("invalid_camera")
        elif (
            not isinstance(self.data, np.ndarray) or self.data.ndim != 2
            or self.data.shape[1] != 3 or not _finite_real(self.data)
        ):
            raise InvalidSensorReading("invalid_points")

        return replace(
            self,
            timestamp_us=int(timestamp),
            data=self.data if isinstance(self.data, CameraImage) else self.data.copy(),
            sensor_to_rig=self.sensor_to_rig.astype(float),
            camera_intrinsics=self.camera_intrinsics.copy() if self.channel == "camera" else None,
        )


def _finite_real(array: np.ndarray) -> bool:
    return array.dtype.kind in "iuf" and np.isfinite(array).all()


def _rigid_transform(matrix: np.ndarray) -> bool:
    if not isinstance(matrix, np.ndarray) or matrix.shape != (4, 4) or not _finite_real(matrix):
        return False
    # Require a proper rotation. Reflections would reverse the rig handedness.
    rotation = matrix[:3, :3].astype(float)
    return (
        np.allclose(matrix[3], [0, 0, 0, 1])
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    )


def _camera_valid(image: CameraImage | np.ndarray, intrinsics: np.ndarray | None) -> bool:
    return (
        isinstance(image, CameraImage)
        and isinstance(intrinsics, np.ndarray) and intrinsics.shape == (3, 3)
        and _finite_real(intrinsics)
        and intrinsics[0, 0] > 0 and intrinsics[1, 1] > 0
        and np.allclose(intrinsics[2], [0, 0, 1])
    )
