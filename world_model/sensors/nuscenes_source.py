"""Read complete sensor frames from a nuScenes scene."""
import asyncio
from collections.abc import AsyncIterator

from world_model.adapters import SensorFrame, read_sensor_frame, scene_frame_count


async def read_nuscenes_frames(dataset, scene: str, count: int | None = None) -> AsyncIterator[SensorFrame]:
    """Read samples in order, loading each on a worker thread."""
    total = scene_frame_count(dataset, scene)
    for index in range(total if count is None else min(count, total)):
        yield await asyncio.to_thread(read_sensor_frame, dataset, scene, index)
