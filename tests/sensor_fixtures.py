"""Camera-only fixture for simulated live capture."""
from collections.abc import AsyncIterator

from world_model.sensors.sensor_reading import SensorReading
from world_model.sensors.mock_source import mock_sensor_readings as mock_sensor_readings


async def mock_camera_readings(count: int = 1) -> AsyncIterator[SensorReading]:
    """Simulate the camera input used by the live capture path."""
    async for reading in mock_sensor_readings(count):
        if reading.channel == "camera":
            yield reading
