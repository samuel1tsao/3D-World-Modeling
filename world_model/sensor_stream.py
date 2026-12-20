"""Match sensor readings and return a complete frame on one asyncio loop."""
from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace

import numpy as np

from world_model.adapters.sensor_frames import SensorFrame
from world_model.geometry.transforms import transform_points
from world_model.sensors.validation import rejection_reason


@dataclass(frozen=True)
class SensorReading:
    """A sensor capture with a shared-clock timestamp and mounting transform."""
    channel: str
    timestamp_us: int
    data: np.ndarray
    sensor_to_rig: np.ndarray
    calibration_version: str
    camera_intrinsics: np.ndarray | None = None

    def snapshot(self):
        """Own the data before a device can reuse its capture buffers."""
        return replace(
            self, timestamp_us=int(self.timestamp_us), data=self.data.copy(),
            sensor_to_rig=self.sensor_to_rig.astype(float),
            camera_intrinsics=None if self.camera_intrinsics is None else self.camera_intrinsics.copy(),
        )


def build_sensor_frame(readings):
    """Combine three matched snapshots using the camera capture as reference."""
    camera = readings["camera"]

    radar = readings["radar"]
    lidar = readings["lidar"]

    return SensorFrame(
        frame_id=uuid.uuid4().hex,
        reference_timestamp_us=camera.timestamp_us,
        capture_timestamps_us={key: item.timestamp_us for key, item in readings.items()},
        image_rgb=camera.data,
        camera_intrinsics=camera.camera_intrinsics,
        rig_to_camera=np.linalg.inv(camera.sensor_to_rig),
        raw_radar_points_xyz_m=radar.data,
        raw_lidar_points_xyz_m=lidar.data,
        radar_points_xyz_m=transform_points(radar.data, radar.sensor_to_rig),
        lidar_points_xyz_m=transform_points(lidar.data, lidar.sensor_to_rig),
        sensor_to_rig={key: item.sensor_to_rig for key, item in readings.items()},
        calibration_version=camera.calibration_version,
    )


class FrameWorker:
    """Match one reading per sensor, using camera capture time as reference.

    Sensor timestamps must use the same clock. Expiration uses monotonic time.
    Readings are replaced while waiting and never reused in another frame.
    """

    def __init__(self, interval_s=0.5, max_skew_us=50_000,
                 timeout_s=1.0, clock=time.monotonic, report=None):
        if interval_s < 0 or max_skew_us < 0 or timeout_s <= 0:
            raise ValueError("Invalid timing configuration")
        self.interval_s = interval_s
        self.max_skew_us, self.timeout_s, self.clock = max_skew_us, timeout_s, clock
        self.pending = {}
        self.unmatched = 0
        self.report = report
        self._last_submission = None
        self._last_timestamps = {}

    def add_sensor_reading(self, sensor_reading: SensorReading) -> SensorFrame | None:
        reason = rejection_reason(sensor_reading, self._last_timestamps.get(sensor_reading.channel, -1))
        if reason:
            if self.report is None:
                raise ValueError(reason)
            self.report(sensor_reading, reason)
            return None

        sensor_reading = sensor_reading.snapshot()
        self._last_timestamps[sensor_reading.channel] = sensor_reading.timestamp_us
        now = self.clock()
        # Clear readings that have waited too long for matching sensors.
        self.expire_readings(now)
        # Keep the newest unmatched reading for this sensor.
        if sensor_reading.channel in self.pending:
            self._discard(sensor_reading.channel, "replaced")
        self.pending[sensor_reading.channel] = (sensor_reading, now)
        return self.try_build_frame()

    def _discard(self, channel, reason):
        reading, _ = self.pending.pop(channel)
        self.unmatched += 1
        if self.report:
            self.report(reading, reason)

    def finish(self):
        for channel in list(self.pending):
            self._discard(channel, "shutdown_incomplete")

    def expire_readings(self, now=None):
        """Discard readings that have waited longer than the timeout."""
        if now is None:
            now = self.clock()
        # Drop incomplete captures that have waited too long for other sensors.
        for channel, (_, arrived) in list(self.pending.items()):
            if now - arrived >= self.timeout_s:
                self._discard(channel, "timeout")

    def flush(self):
        """Attempt a submission, including when no new reading has arrived."""
        self.expire_readings()
        return self.try_build_frame()

    def try_build_frame(self):
        """Return a frame when pending readings match, or None."""
        now = self.clock()
        # Expire old readings before checking for a complete frame.
        if len(self.pending) != 3:
            return None
        readings = {k: value[0] for k, value in self.pending.items()}
        timestamps = {k: r.timestamp_us for k, r in readings.items()}
        # Replace the oldest reading when capture times are too far apart.
        if max(timestamps.values()) - min(timestamps.values()) > self.max_skew_us:
            oldest = min(timestamps, key=timestamps.get)
            self._discard(oldest, "skew")
            return None
        if len({r.calibration_version for r in readings.values()}) != 1:
            if self.report:
                self._discard(min(timestamps, key=timestamps.get), "calibration_mismatch")
                return None
            raise ValueError("Sensor calibration versions do not match")
        # Wait for the submission interval before building another frame.
        if self._last_submission is not None and now - self._last_submission < self.interval_s:
            return None
        frame = build_sensor_frame(readings)
        # Each reading belongs to at most one submitted frame.
        self.pending.clear()
        self._last_submission = now
        return frame


async def mock_sensor_readings(count: int = 5) -> AsyncIterator[SensorReading]:
    """Yield small synthetic captures with mounting offsets in meters."""
    offsets = {"camera": (1.5, 0, 1.8), "radar": (2, 0, .6), "lidar": (0, 0, 2.1)}
    for i in range(count):
        for channel, offset in offsets.items():
            # Mock captures have a common clock and small per-sensor offsets.
            transform = np.eye(4)
            transform[:3, 3] = offset
            image = channel == "camera"
            yield SensorReading(channel, i * 500_000 + {"camera": 0, "radar": 3_000, "lidar": 8_000}[channel],
                                np.zeros((48, 64, 3), dtype=np.uint8) if image else np.array([[1., 0., 0.]]),
                                transform, "mock-v1", np.eye(3) if image else None)
        await asyncio.sleep(.5)
