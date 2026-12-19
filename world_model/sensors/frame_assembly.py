"""Assemble sensor frames from streams of individual sensor readings."""
import asyncio
import math
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable

from world_model.adapters import SensorFrame
from world_model.sensor_stream import FrameWorker, SensorReading


def warn_reading(sensor_reading: SensorReading, reason: str) -> None:
    warnings.warn(f"{sensor_reading.channel} at {sensor_reading.timestamp_us} us: {reason}", stacklevel=2)


async def expire_unmatched_readings(frame_assembler: FrameWorker, check_interval_s: float) -> None:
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

    Each iteration receives one reading from any channel. The worker keeps
    unmatched readings and returns a frame only when all three channels match.
    The caller receives each completed frame through yield.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0 or type(max_skew_us) is not int or max_skew_us < 0:
        raise ValueError("Invalid capture timing")
    frame_assembler = FrameWorker(interval_s=0, max_skew_us=max_skew_us, timeout_s=timeout_s, report=report)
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
