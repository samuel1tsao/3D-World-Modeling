"""Adapter for live camera, radar and LiDAR devices."""
from collections.abc import AsyncIterator

from world_model.sensors.sensor_reading import SensorReading


def read_live_sensor_readings() -> AsyncIterator[SensorReading]:
    """Return one async stream containing readings from all three devices.

    A hardware adapter should timestamp each capture in the shared clock,
    attach its calibration and yield SensorReading objects as devices produce
    them. The frame assembler matches readings across channels.
    """
    raise NotImplementedError("Live sensors are not configured. Implement read_live_sensor_readings() for your devices.")
