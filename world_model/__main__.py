"""Start the website from an IDE or with python -m world_model."""

from __future__ import annotations

import asyncio
import logging
import math
import sys
import threading
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, aclosing, contextmanager
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from world_model import Scene, config
from world_model.adapters import SensorFrame, load_nuscenes_dataset
from world_model.models import ModelInference
from world_model.models.consumer import ModelConsumer
from world_model.models.model_selection import ModelSelection
from world_model.pipeline.publisher import publish_sensor_frames
from world_model.pipeline.pubsub import FrameBus
from world_model.recording.consumer import write_sensor_frames
from world_model.recording.webcam_recorder import WebcamRecorder
from world_model.sensors import live_source
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.sensor_reading import SensorReading
from world_model.viewer import ViewerPlayback
from world_model.viewer.web_viewer import WebViewer
from world_model.viewer.viewer_interface import SceneReceiver
from world_model.viewer.web_preview import WebPreview
from world_model.world.builder import WorldBuilder


async def run_capture(
    sensor_frames: AsyncIterable[SensorFrame],
    write_sensor_frame: Callable[[SensorFrame], None] | None = None,
    handle_scene: Callable[[Scene], None] | None = None,
    *,
    viewer: SceneReceiver | None = None,
    recorder_capacity: int = config.RECORDER_CAPACITY,
    recording_interval_s: float = 0,
    stop_capture: asyncio.Event | None = None,
    builder: WorldBuilder = WorldBuilder(),
    model: ModelInference | None = None,
) -> int:
    """Publish once. Only subscribe a recorder when the caller supplies a writer."""
    bus = FrameBus()
    model_subscription = bus.subscribe("model", capacity=1, overflow="drop_oldest")
    model_consumer = ModelConsumer(model=model, builder=builder)

    def deliver(scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        if viewer is not None:
            viewer.receive_scene(scene, frame, processing_ms)
        if handle_scene is not None:
            handle_scene(scene)

    async with asyncio.TaskGroup() as tasks:
        if write_sensor_frame is not None:
            recording = bus.subscribe("recorder", capacity=recorder_capacity, min_interval_s=recording_interval_s)
            tasks.create_task(write_sensor_frames(recording, write_sensor_frame))
        tasks.create_task(model_consumer.run(model_subscription, deliver))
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
    return model_subscription.dropped


async def discover_active_sensors(camera_readings: AsyncIterator[SensorReading]) -> dict[str, SensorReading]:
    """Return the first reading from each active sensor, keyed by channel."""
    # The webcam is the only supported live device. Require a successful first read.
    first_image = await anext(camera_readings)
    return {first_image.channel: first_image}


async def live_sensor_frames() -> AsyncGenerator[SensorFrame, None]:
    """Yield assembled SensorFrames from the readings of active live sensors."""
    camera_readings = live_source.read_camera()
    try:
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
    finally:
        # Closing the stream waits for any pending USB read, then releases the camera.
        await camera_readings.aclose()


@contextmanager
def capture_worker(
    receiver: SceneReceiver,
    frames: AsyncIterable[SensorFrame],
    builder: WorldBuilder,
    model: ModelInference | None,
    write_sensor_frame: Callable[[SensorFrame], None] | None = None,
    *,
    recording_interval_s: float = 0,
    drain_on_close: bool = False,
):
    """Run capture in the background and optionally drain the recorder on close."""
    stop_capture = asyncio.Event() if drain_on_close else None

    async def capture() -> None:
        try:
            await run_capture(frames, write_sensor_frame, viewer=receiver, builder=builder, model=model,
                              recording_interval_s=recording_interval_s, stop_capture=stop_capture)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logging.exception("Viewer capture failed")
            receiver.finish(exc)
        else:
            receiver.finish()

    with asyncio.Runner() as runner:
        loop = runner.get_loop()
        task = loop.create_task(capture())
        worker = threading.Thread(target=loop.run_until_complete, args=(task,), name="viewer-capture")
        worker.start()
        try:
            yield
        finally:
            loop.call_soon_threadsafe(stop_capture.set if stop_capture is not None else task.cancel)
            worker.join()


def run_web_viewer(builder: WorldBuilder, model: ModelInference | None) -> None:
    """Configure stored playback and start the live capture pipeline only on demand."""
    initial = ViewerPlayback(None, "", 0)

    def load_nuscenes():
        return load_nuscenes_dataset(config.NUSCENES_ROOT, version=config.NUSCENES_VERSION)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-loader") as loader, ExitStack() as live_worker:
        selection = ModelSelection(loader, config.WEIGHTS_ROOT, model)
        active_feed: WebPreview | None = None
        recorder: WebcamRecorder | None = None

        def live_feed() -> WebPreview | None:
            return active_feed

        def stop_live_feed() -> None:
            nonlocal active_feed
            if recorder is not None:
                raise ValueError("Stop recording before leaving Live sensors")
            if active_feed is not None:
                live_worker.close()
                active_feed = None

        def start_live_feed() -> None:
            nonlocal active_feed
            if active_feed is not None:
                return
            feed = WebPreview()
            live_worker.enter_context(capture_worker(feed, live_sensor_frames(), builder, selection))
            active_feed = feed

        def start_recording() -> None:
            nonlocal active_feed, recorder
            if recorder is not None:
                raise ValueError("A recording is already active")
            if active_feed is None or active_feed.snapshot().ended:
                raise ValueError("Start the live camera before recording")
            new_recorder = WebcamRecorder(config.RECORDINGS_ROOT)
            live_worker.close()
            feed = WebPreview()
            live_worker.enter_context(capture_worker(
                feed, live_sensor_frames(), builder, selection, new_recorder.write_sensor_frame,
                recording_interval_s=config.RECORDING_INTERVAL_S, drain_on_close=True,
            ))
            active_feed = feed
            recorder = new_recorder

        def stop_recording() -> str:
            nonlocal active_feed, recorder
            if recorder is None or active_feed is None:
                raise ValueError("No recording is active")
            live_worker.close()
            error = active_feed.snapshot().error
            try:
                if error:
                    raise OSError(f"Recording failed: {error}")
                recorder.finish()
                return recorder.output.name
            finally:
                recorder = None
                active_feed = None
                start_live_feed()

        viewer = WebViewer(initial, config.NUSCENES_SCENE, start_frame=config.START_FRAME, port=config.WEB_PORT,
                           max_range_m=builder.max_range_m, fps=config.FPS, recordings_root=config.RECORDINGS_ROOT,
                           load_nuscenes=load_nuscenes, live_feed=live_feed,
                           start_live_feed=start_live_feed, stop_live_feed=stop_live_feed,
                           start_recording=start_recording, stop_recording=stop_recording,
                           is_recording=lambda: recorder is not None, model_selection=selection)
        with capture_worker(viewer, initial.sensor_frames(), builder, selection):
            viewer.run()


def main(*, model: ModelInference | None = None) -> None:
    """Start the configured application. Sensor and model selection happen in the browser."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("nuScenes %s (%s) | Recordings %s | Weights %s",
                 config.NUSCENES_ROOT, config.NUSCENES_VERSION,
                 config.RECORDINGS_ROOT, config.WEIGHTS_ROOT)
    if config.LIDAR_STRIDE < 1 or config.FPS <= 0:
        raise ValueError("LIDAR_STRIDE and FPS must be positive")
    if not math.isfinite(config.RECORDING_INTERVAL_S) or config.RECORDING_INTERVAL_S < 0:
        raise ValueError("RECORDING_INTERVAL_S must be finite and nonnegative")
    if not 0 <= config.WEB_PORT <= 65535:
        raise ValueError("WEB_PORT (WORLD_MODEL_PORT) must be between 0 and 65535")
    builder = WorldBuilder(
        grid_range_m=config.GRID_RANGE_M, cell_size_m=config.CELL_SIZE_M,
        max_range_m=config.MAX_RANGE_M, lidar_stride=config.LIDAR_STRIDE,
    )
    run_web_viewer(builder, model)


if __name__ == "__main__":
    main()
