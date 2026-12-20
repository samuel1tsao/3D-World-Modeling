"""Build scenes from the latest available frames."""
import asyncio
from collections.abc import Callable

from world_model import Scene
from world_model.adapters import SensorFrame, scene_from_sensor_frame
from world_model.pipeline.pubsub import Subscription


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
