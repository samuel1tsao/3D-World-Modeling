"""In-memory sensor assembly and FIFO handoff.

The assembler and queue are intended for a single asyncio event loop. Sources
transfer ownership of reading arrays until assembly has finished.
"""
from __future__ import annotations

import asyncio
import time
import uuid
import warnings
from dataclasses import dataclass

import numpy as np

from world_model.adapters.sensor_frames import SensorFrame


@dataclass(frozen=True)
class SensorReading:
    """A sensor capture with a shared-clock timestamp and mounting transform."""
    channel: str
    timestamp_us: int
    data: np.ndarray
    sensor_to_rig: np.ndarray
    calibration_version: str
    camera_intrinsics: np.ndarray | None = None


def _array_bytes(frames):
    # Count shared backing allocations once, including views into the same array.
    allocations = {}
    for frame in frames:
        values = vars(frame).values()
        for value in values:
            for array in (value.values() if isinstance(value, dict) else (value,)):
                if isinstance(array, np.ndarray):
                    root = array
                    while isinstance(root.base, np.ndarray):
                        root = root.base
                    allocations[id(root)] = root.nbytes
    return sum(allocations.values())


class FrameQueue:
    """FIFO frame references with oldest-frame eviction and payload warnings."""

    def __init__(self, capacity=100, warning_bytes=512 * 1024 * 1024):
        if capacity < 1 or warning_bytes < 1:
            raise ValueError("capacity and warning_bytes must be positive")
        self._queue = asyncio.Queue(maxsize=capacity)
        self.warning_bytes = warning_bytes
        self.evicted = 0

    @property
    def depth(self):
        return self._queue.qsize()

    @property
    def queued_bytes(self):
        return _array_bytes(self._queue._queue)

    def put(self, frame):
        # Evict the oldest waiting frame when the queue is full.
        if self._queue.full():
            self._queue.get_nowait()
            self._queue.task_done()
            self.evicted += 1
        self._queue.put_nowait(frame)
        # Estimate queued array memory, excluding frames held by consumers.
        size = self.queued_bytes
        if size >= self.warning_bytes:
            warnings.warn(f"Queued sensor payload is approximately {size} bytes", UserWarning, stacklevel=2)

    async def get(self):
        frame = await self._queue.get()
        # Mark the queue handoff complete when the consumer takes the frame.
        self._queue.task_done()
        return frame


class FrameWorker:
    """Match one reading per sensor, using camera capture time as reference.

    Sensor timestamps must use the same clock. Expiration uses monotonic time.
    Readings are replaced while waiting and never reused in another frame.
    """

    def __init__(self, queue, interval_s=0.5, max_skew_us=50_000,
                 timeout_s=1.0, clock=time.monotonic):
        if interval_s < 0 or max_skew_us < 0 or timeout_s <= 0:
            raise ValueError("Invalid timing configuration")
        self.queue, self.interval_s = queue, interval_s
        self.max_skew_us, self.timeout_s, self.clock = max_skew_us, timeout_s, clock
        self.pending = {}
        self.unmatched = 0
        self._last_submission = None
        self._last_timestamps = {}

    def add(self, reading):
        # Validate the ordering and shapes needed for matching and transforms.
        if reading.channel not in ("camera", "radar", "lidar"):
            raise ValueError("Unknown sensor channel")
        if reading.timestamp_us <= self._last_timestamps.get(reading.channel, -1):
            raise ValueError("Sensor timestamps must increase per channel")
        if reading.sensor_to_rig.shape != (4, 4):
            raise ValueError("sensor_to_rig must be 4x4")
        if reading.channel == "camera" and (reading.camera_intrinsics is None or reading.camera_intrinsics.shape != (3, 3)):
            raise ValueError("Camera intrinsics must be 3x3")
        if reading.channel != "camera" and (reading.data.ndim != 2 or reading.data.shape[1] != 3):
            raise ValueError("Point arrays must have shape (N, 3)")
        self._last_timestamps[reading.channel] = reading.timestamp_us
        now = self.clock()
        # Clear readings that have waited too long for matching sensors.
        self._expire(now)
        # Keep the newest unmatched reading for this sensor.
        if reading.channel in self.pending:
            self.unmatched += 1
        self.pending[reading.channel] = (reading, now)
        return self.flush()

    def submit_frame(self, frame, *, force=False):
        """Queue an already assembled frame, preserving its source identity."""
        now = self.clock()
        if not force and self._last_submission is not None and now - self._last_submission < self.interval_s:
            return False
        self.queue.put(frame)
        self._last_submission = now
        return True

    def _expire(self, now):
        # Drop incomplete captures that have waited too long for other sensors.
        for channel, (_, arrived) in list(self.pending.items()):
            if now - arrived >= self.timeout_s:
                del self.pending[channel]
                self.unmatched += 1

    def flush(self):
        """Attempt a submission, including when no new reading has arrived."""
        now = self.clock()
        # Expire old readings before checking for a complete frame.
        self._expire(now)
        if len(self.pending) != 3:
            return None
        readings = {k: value[0] for k, value in self.pending.items()}
        timestamps = {k: r.timestamp_us for k, r in readings.items()}
        # Replace the oldest reading when capture times are too far apart.
        if max(timestamps.values()) - min(timestamps.values()) > self.max_skew_us:
            oldest = min(timestamps, key=timestamps.get)
            del self.pending[oldest]
            self.unmatched += 1
            return None
        if len({r.calibration_version for r in readings.values()}) != 1:
            raise ValueError("Sensor calibration versions do not match")
        # Wait for the submission interval before building another frame.
        if self._last_submission is not None and now - self._last_submission < self.interval_s:
            return None
        camera = readings["camera"]

        def transform(reading):
            # Rotate sensor-space points, then add the mounting offset in meters.
            matrix = reading.sensor_to_rig
            return reading.data @ matrix[:3, :3].T + matrix[:3, 3]

        # Copy sensor-owned arrays and retain capture times and transforms.
        frame = SensorFrame(
            frame_id=uuid.uuid4().hex, reference_timestamp_us=camera.timestamp_us,
            image_rgb=camera.data.copy(), capture_timestamps_us=timestamps,
            camera_intrinsics=camera.camera_intrinsics.copy(),
            rig_to_camera=np.linalg.inv(camera.sensor_to_rig),
            radar_points_xyz_m=transform(readings["radar"]),
            lidar_points_xyz_m=transform(readings["lidar"]),
            sensor_to_rig={k: r.sensor_to_rig.copy() for k, r in readings.items()},
            calibration_version=camera.calibration_version,
        )
        # Each reading belongs to at most one submitted frame.
        self.pending.clear()
        self._last_submission = now
        self.queue.put(frame)
        return frame


async def mock_sensor_readings(count=5):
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


async def run_worker(worker, source):
    """Consume async sensor readings and submit assembled frames."""
    async for reading in source:
        worker.add(reading)


class FrameConsumer:
    """Take frames in FIFO order and turn them into application state."""

    def __init__(self, queue, process):
        self.queue = queue
        self.process = process

    async def consume_one(self):
        frame = await self.queue.get()
        return self.process(frame)
