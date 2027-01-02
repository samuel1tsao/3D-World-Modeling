"""Generate synthetic camera, radar and LiDAR readings."""
import asyncio
import itertools
from io import BytesIO
from collections.abc import AsyncIterator

import numpy as np

from PIL import Image

from world_model.recording.recording_consumer import RecordingConsumer
from world_model.sensors.camera_image import CameraImage
from world_model.sensors.sensor_reading import SensorReading


def camera_image(rgb: np.ndarray, encoding: str = "PNG") -> CameraImage:
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format=encoding)
    return CameraImage(buffer.getvalue())


async def mock_sensor_readings(count: int | None = 5) -> AsyncIterator[SensorReading]:
    """Yield synthetic readings at 2 Hz, continuously when count is None."""
    offsets = {"camera": (1.5, 0, 1.8), "radar": (2, 0, .6), "lidar": (0, 0, 2.1)}
    for i in itertools.count() if count is None else range(count):
        if i > 0:
            await asyncio.sleep(.5)
        for channel, offset in offsets.items():
            # Mock captures have a common clock and small per-sensor offsets.
            transform = np.eye(4)
            transform[:3, 3] = offset
            image = channel == "camera"
            yield SensorReading(channel, i * 500_000 + {"camera": 0, "radar": 3_000, "lidar": 8_000}[channel],
                                camera_image(np.zeros((48, 64, 3), dtype=np.uint8)) if image else np.array([[1., 0., 0.]]),
                                transform, "mock-v1", np.eye(3) if image else None)


async def mock_camera_readings(count: int | None = 1) -> AsyncIterator[SensorReading]:
    """Simulate the camera input used by the live capture path."""
    async for reading in mock_sensor_readings(count):
        if reading.channel == "camera":
            yield reading


class RecordingProbe(RecordingConsumer):
    """Exercise the real queue loop with a test callback instead of disk writes."""

    def __init__(self, write):
        self.write_sensor_frame = write
