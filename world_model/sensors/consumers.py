"""The two queues drain independently. Blocking work runs on worker threads."""
import asyncio
from collections.abc import Callable

from world_model import Scene
from world_model.adapters import SensorFrame, scene_from_sensor_frame
from world_model.pubsub import Subscription


async def write_sensor_frames(
    recording_subscription: Subscription,
    write_sensor_frame: Callable[[SensorFrame], None],
) -> None:
    """Read complete frames from the recorder's queue and write them in order."""
    async for sensor_frame in recording_subscription:
        await asyncio.to_thread(write_sensor_frame, sensor_frame)
    if recording_subscription.failed:
        raise BufferError("Recorder queue overflow. Recording is incomplete.")


async def update_world_from_sensor_frames(
    world_subscription: Subscription,
    handle_scene: Callable[[Scene], None],
    *,
    build_scene: Callable[[SensorFrame], Scene] = scene_from_sensor_frame,
) -> None:
    """Build a scene from each queued frame and send it to the scene callback."""
    async for sensor_frame in world_subscription:
        scene = await asyncio.to_thread(build_scene, sensor_frame)
        handle_scene(scene)
