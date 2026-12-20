"""Write queued frames in capture order."""
import asyncio
from collections.abc import Callable

from world_model.adapters import SensorFrame
from world_model.pipeline.pubsub import Subscription


async def write_sensor_frames(
    recording_subscription: Subscription,
    write_sensor_frame: Callable[[SensorFrame], None],
) -> None:
    """Read complete frames from the recorder's queue and write them in order."""
    async for sensor_frame in recording_subscription:
        await asyncio.to_thread(write_sensor_frame, sensor_frame)
    if recording_subscription.failed:
        raise BufferError("Recorder queue overflow. Recording is incomplete.")
