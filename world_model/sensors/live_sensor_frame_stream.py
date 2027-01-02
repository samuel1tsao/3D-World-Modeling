"""Discover live sensors and yield assembled frames to the frame pipeline."""
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing

from world_model.adapters import SensorFrame
from world_model.sensors import webcam_source
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.sensor_reading import SensorReading


async def discover_active_sensors(camera_readings: AsyncIterator[SensorReading]) -> dict[str, SensorReading]:
    """Return the first reading from each active sensor, keyed by channel."""
    # The webcam is the only supported live device. Require a successful first read.
    first_image = await anext(camera_readings)
    return {first_image.channel: first_image}


async def live_sensor_frames() -> AsyncGenerator[SensorFrame, None]:
    """Yield assembled SensorFrames from the readings of active live sensors."""
    async with aclosing(webcam_source.read_camera()) as camera_readings:
        first_readings = await discover_active_sensors(camera_readings)
        active_channels = set(first_readings)
        image = first_readings["camera"].data
        logging.info("Active sensors %s, camera %dx%d", sorted(active_channels), image.width, image.height)

        async def sensor_readings() -> AsyncIterator[SensorReading]:
            # Send the readings used for discovery before asking for more.
            for reading in first_readings.values():
                yield reading
            async for reading in camera_readings:
                yield reading

        frames = assemble_sensor_frames(sensor_readings(), active_channels=active_channels)
        async with aclosing(frames):
            async for frame in frames:
                yield frame
