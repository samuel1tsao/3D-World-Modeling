"""Run the frame pipeline on the caller's event loop or in a dedicated thread."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterable, Callable, Iterator
from contextlib import contextmanager

from world_model import Scene, config
from world_model.adapters import SensorFrame
from world_model.models import ModelInference
from world_model.models.inference_consumer import InferenceConsumer
from world_model.pipeline.frame_bus import FrameBus
from world_model.pipeline.frame_publisher import publish_sensor_frames
from world_model.recording.recording_consumer import write_sensor_frames
from world_model.pipeline.scene_receiver import SceneReceiver
from world_model.world.world_builder import WorldBuilder


async def run_capture(
    sensor_frames: AsyncIterable[SensorFrame],
    write_sensor_frame: Callable[[SensorFrame], None] | None = None,
    handle_scene: Callable[[Scene], None] | None = None,
    *,
    receiver: SceneReceiver | None = None,
    recorder_capacity: int = config.RECORDER_CAPACITY,
    recording_interval_s: float = 0,
    stop_capture: asyncio.Event | None = None,
    builder: WorldBuilder = WorldBuilder(),
    model: ModelInference | None = None,
) -> int:
    """Publish frames until the source ends or capture stops, then drain accepted work.

    A writer enables the recording queue. Return the number of frames skipped
    by the inference subscription while it was busy.
    """
    bus = FrameBus()
    inference_subscription = bus.subscribe("inference", capacity=1, overflow="drop_oldest")
    inference_consumer = InferenceConsumer(model=model, builder=builder)

    def deliver(scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        if receiver is not None:
            receiver.receive_scene(scene, frame, processing_ms)
        if handle_scene is not None:
            handle_scene(scene)

    async with asyncio.TaskGroup() as tasks:
        if write_sensor_frame is not None:
            recording_subscription = bus.subscribe(
                "recorder", capacity=recorder_capacity, overflow="fail", min_interval_s=recording_interval_s,
            )
            tasks.create_task(write_sensor_frames(recording_subscription, write_sensor_frame))
        tasks.create_task(inference_consumer.run(inference_subscription, deliver))
        publisher = tasks.create_task(publish_sensor_frames(sensor_frames, bus))
        if stop_capture is not None:
            async def stop_publisher() -> None:
                await stop_capture.wait()
                # Closing the publisher lets the recorder drain all queued frames.
                publisher.cancel()

            stopper = tasks.create_task(stop_publisher())
            try:
                await asyncio.wait({publisher})
            finally:
                stopper.cancel()

    source_error = None if publisher.cancelled() else publisher.result()
    if source_error is not None:
        raise source_error
    return inference_subscription.dropped


@contextmanager
def start_frame_pipeline_in_thread(
    receiver: SceneReceiver,
    frames: AsyncIterable[SensorFrame],
    builder: WorldBuilder,
    model: ModelInference | None,
    write_sensor_frame: Callable[[SensorFrame], None] | None = None,
    *,
    recording_interval_s: float = 0,
    drain_on_close: bool = False,
) -> Iterator[None]:
    """Start run_capture on a dedicated thread and join it when the context exits.

    Live recording stops the publisher first so queued writes can finish.
    Preview and replay can cancel the whole pipeline immediately.
    """
    stop_capture = asyncio.Event() if drain_on_close else None

    async def capture() -> None:
        try:
            await run_capture(frames, write_sensor_frame, receiver=receiver, builder=builder, model=model,
                              recording_interval_s=recording_interval_s, stop_capture=stop_capture)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logging.exception("Frame pipeline failed")
            receiver.finish(exc)
        else:
            receiver.finish()

    with asyncio.Runner() as runner:
        loop = runner.get_loop()
        task = loop.create_task(capture())
        worker = threading.Thread(target=loop.run_until_complete, args=(task,), name="frame-pipeline")
        worker.start()
        try:
            yield
        finally:
            loop.call_soon_threadsafe(stop_capture.set if stop_capture is not None else task.cancel)
            worker.join()
