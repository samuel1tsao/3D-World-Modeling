"""Generate synthetic camera, radar and LiDAR readings."""
import asyncio
from collections.abc import AsyncIterator

import numpy as np

from .sensor_reading import SensorReading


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
