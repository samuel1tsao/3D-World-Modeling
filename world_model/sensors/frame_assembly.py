"""Assemble sensor frames from streams of individual sensor readings."""
import asyncio
import math
import time
import uuid
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable

import numpy as np

from world_model.adapters import SensorFrame
from world_model.geometry.transforms import transform_points

from .sensor_reading import InvalidSensorReading, SensorReading


def build_sensor_frame(readings: dict[str, SensorReading]) -> SensorFrame:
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


class FrameAssembler:
    """Match one reading per sensor, using camera capture time as reference.

    Sensor timestamps must use the same clock. Expiration uses monotonic time.
    Readings are replaced while waiting and never reused in another frame.
    """

    def __init__(
        self,
        interval_s: float = 0.5,
        max_skew_us: int = 50_000,
        timeout_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        report: Callable[[SensorReading, str], None] | None = None,
    ) -> None:
        if interval_s < 0 or max_skew_us < 0 or timeout_s <= 0:
            raise ValueError("Invalid timing configuration")
        self.interval_s = interval_s
        self.max_skew_us, self.timeout_s, self.clock = max_skew_us, timeout_s, clock
        self.pending: dict[str, tuple[SensorReading, float]] = {}
        self.unmatched = 0
        self.report = report
        self._last_submission = None
        self._last_timestamps: dict[str, int] = {}

    def add_sensor_reading(self, sensor_reading: SensorReading) -> SensorFrame | None:
        channel = sensor_reading.channel
        last_timestamp = self._last_timestamps.get(channel, -1) if isinstance(channel, str) else -1
        try:
            sensor_reading = sensor_reading.validated_snapshot(last_timestamp)
        except InvalidSensorReading as error:
            if self.report is None:
                raise
            self.report(sensor_reading, str(error))
            return None

        self._last_timestamps[sensor_reading.channel] = sensor_reading.timestamp_us
        now = self.clock()
        # Clear readings that have waited too long for matching sensors.
        self.expire_readings(now)
        # Keep the newest unmatched reading for this sensor.
        if sensor_reading.channel in self.pending:
            self._discard(sensor_reading.channel, "replaced")
        self.pending[sensor_reading.channel] = (sensor_reading, now)
        return self.try_build_frame()

    def _discard(self, channel: str, reason: str) -> None:
        reading, _ = self.pending.pop(channel)
        self.unmatched += 1
        if self.report:
            self.report(reading, reason)

    def finish(self) -> None:
        for channel in list(self.pending):
            self._discard(channel, "shutdown_incomplete")

    def expire_readings(self, now: float | None = None) -> None:
        """Discard readings that have waited longer than the timeout."""
        if now is None:
            now = self.clock()
        # Drop incomplete captures that have waited too long for other sensors.
        for channel, (_, arrived) in list(self.pending.items()):
            if now - arrived >= self.timeout_s:
                self._discard(channel, "timeout")

    def flush(self) -> SensorFrame | None:
        """Attempt a submission, including when no new reading has arrived."""
        self.expire_readings()
        return self.try_build_frame()

    def try_build_frame(self) -> SensorFrame | None:
        """Return a frame when pending readings match, or None."""
        now = self.clock()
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


def warn_reading(sensor_reading: SensorReading, reason: str) -> None:
    warnings.warn(f"{sensor_reading.channel} at {sensor_reading.timestamp_us} us: {reason}", stacklevel=2)


async def expire_unmatched_readings(frame_assembler: FrameAssembler, check_interval_s: float) -> None:
    """Remove readings that have waited too long, even if no new input arrives."""
    while True:
        await asyncio.sleep(check_interval_s)
        frame_assembler.expire_readings()


async def assemble_sensor_frames(
    combined_sensor_readings: AsyncIterable[SensorReading],
    *,
    max_skew_us: int = 50_000,
    timeout_s: float = 1.0,
    report: Callable[[SensorReading, str], None] = warn_reading,
) -> AsyncIterator[SensorFrame]:
    """Match camera, radar and LiDAR readings from one combined async stream.

    Each iteration receives one reading from any channel. The assembler keeps
    unmatched readings and returns a frame only when all three channels match.
    The caller receives each completed frame through yield.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0 or type(max_skew_us) is not int or max_skew_us < 0:
        raise ValueError("Invalid capture timing")
    frame_assembler = FrameAssembler(interval_s=0, max_skew_us=max_skew_us, timeout_s=timeout_s, report=report)
    expiry_task = asyncio.create_task(expire_unmatched_readings(frame_assembler, min(timeout_s, 0.1)))
    try:
        async for sensor_reading in combined_sensor_readings:
            completed_frame = frame_assembler.add_sensor_reading(sensor_reading)
            if completed_frame is None:
                continue
            yield completed_frame
    finally:
        expiry_task.cancel()
        try:
            await expiry_task
        except asyncio.CancelledError:
            pass
        frame_assembler.finish()
