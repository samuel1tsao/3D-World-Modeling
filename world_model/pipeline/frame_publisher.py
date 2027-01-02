"""Publish frames from an async source to the frame bus."""
import asyncio
from collections.abc import AsyncIterable

from world_model.adapters import SensorFrame
from world_model.pipeline.frame_bus import FrameBus


async def publish_sensor_frames(sensor_frames: AsyncIterable[SensorFrame], bus: FrameBus) -> Exception | None:
    """Close the bus after publishing so subscribers can drain their queues."""
    try:
        async for sensor_frame in sensor_frames:
            failed_subscriptions = bus.publish(sensor_frame)
            if failed_subscriptions:
                break
            # Let subscribers run even when the source already has more frames.
            await asyncio.sleep(0)
    except Exception as exc:
        # Return the source error after subscribers have drained their queues.
        return exc
    finally:
        bus.close()
        if hasattr(sensor_frames, "aclose"):
            await sensor_frames.aclose()
    return None
