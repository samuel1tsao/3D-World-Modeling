"""Start the website from an IDE or with python -m world_model."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, aclosing, contextmanager
from dataclasses import replace
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from world_model import Box3D, Camera, PointCloud, Pose, Scene, config
from world_model.adapters import SensorFrame, load_nuscenes_dataset, scene_frame_count
from world_model.models import ModelInference
from world_model.models.consumer import ModelConsumer
from world_model.models.model_selection import ModelSelection
from world_model.pipeline.publisher import publish_sensor_frames
from world_model.pipeline.pubsub import FrameBus
from world_model.recording.consumer import write_sensor_frames
from world_model.recording.frame_log import log_sensor_frame
from world_model.recording.recorder import NuScenesRecorder
from world_model.recording.webcam_recorder import WebcamRecorder
from world_model.rendering import BoxStyle, CameraStyle, PointStyle, draw_scene
from world_model.rendering.matplotlib import MatplotlibDrawingBackend
from world_model.sensors import live_source
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.nuscenes_source import read_nuscenes_frames
from world_model.sensors.sensor_reading import SensorReading
from world_model.viewer import ViewerPlayback
from world_model.viewer.web_viewer import WebViewer
from world_model.viewer.viewer_interface import SceneReceiver, Viewer
from world_model.viewer.matplotlib_viewer import MatplotlibViewer
from world_model.viewer.web_preview import WebPreview
from world_model.world.builder import WorldBuilder


def run_synthetic_demo() -> None:
    """Display a minimal synthetic scene without requiring nuScenes data."""
    scene = Scene(
        boxes=(Box3D.from_center([8, 0, 1], [4, 2, 2], label="Vehicle"),),
        points=(PointCloud([[6, 0, 0], [8, 1, 0.5], [9, -1, 0.8]], label="Sensor returns"),),
        cameras=(Camera(Pose([0, 0, 1.7], [1, 0, 0]), label="Front camera"),),
        title="Synthetic sensor scene",
    )
    draw_scene(
        scene,
        MatplotlibDrawingBackend(),
        pov=Pose([10, -18, 8], [-4, 18, -6]),
        box_styles={"Vehicle": BoxStyle(color="#9141a1")},
        point_styles={"Sensor returns": PointStyle(color="#477663", size=24)},
    )
    plt.show()


async def run_capture(
    sensor_frames: AsyncIterable[SensorFrame],
    write_sensor_frame: Callable[[SensorFrame], None] | None = None,
    handle_scene: Callable[[Scene], None] | None = None,
    *,
    viewer: SceneReceiver | None = None,
    recorder_capacity: int = config.RECORDER_CAPACITY,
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
            recording = bus.subscribe("recorder", capacity=recorder_capacity)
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


async def live_sensor_frames(count: int | None = None) -> AsyncGenerator[SensorFrame, None]:
    """Yield assembled SensorFrames from the readings of active live sensors."""
    camera_readings = live_source.read_camera()
    try:
        first_readings = await discover_active_sensors(camera_readings)
        active_channels = set(first_readings)
        height, width = first_readings["camera"].data.shape[:2]
        logging.info("Active sensors %s, camera %dx%d", sorted(active_channels), width, height)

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
                if count is not None:
                    count -= 1
                    if count == 0:
                        return
    finally:
        # Closing the stream waits for any pending USB read, then releases the camera.
        await camera_readings.aclose()


async def run_capture_without_viewer(*, builder: WorldBuilder, model: ModelInference | None) -> None:
    """Connect the selected source to the capture consumers."""
    def handle_scene(scene: Scene) -> None:
        grid = scene.occupancy_grid
        print("World updated", scene.frame_id, "occupied cells", grid.occupied.sum() if grid else "unavailable")

    if config.STARTUP == "capture_live":
        if config.RECORD_LIVE and config.CAPTURE_COUNT is None:
            raise ValueError("RECORD_LIVE requires a finite CAPTURE_COUNT")
        webcam_recorder = WebcamRecorder(config.RECORDINGS_ROOT) if config.RECORD_LIVE else None
        write_frame = log_sensor_frame
        if webcam_recorder is not None:
            print("Recording webcam to", webcam_recorder.output, flush=True)
            write_frame = webcam_recorder.write_sensor_frame
        await run_capture(live_sensor_frames(config.CAPTURE_COUNT), write_frame, handle_scene, model=model, builder=builder)
        if webcam_recorder is not None:
            await asyncio.to_thread(webcam_recorder.finish)
            print(f'Saved {webcam_recorder.output}')
        return

    dataset = load_nuscenes_dataset(config.NUSCENES_ROOT, version=config.NUSCENES_VERSION)
    frames = read_nuscenes_frames(dataset, config.NUSCENES_SCENE, config.CAPTURE_COUNT)
    recorder = NuScenesRecorder(source_dataset=dataset, source_scene=config.NUSCENES_SCENE,
                                recording_root=config.RECORDINGS_ROOT)
    if recorder.output is not None:
        print("Recording", config.NUSCENES_SCENE, "to", recorder.output, flush=True)
    skipped = await run_capture(frames, recorder.write_sensor_frame, handle_scene, model=model, builder=builder)
    await asyncio.to_thread(recorder.finish)
    if recorder.output is not None:
        print("Recorded", len(recorder.samples), "frames in", recorder.output)
    print("Skipped world updates", skipped)


@contextmanager
def capture_worker(
    receiver: SceneReceiver,
    frames: AsyncIterable[SensorFrame],
    builder: WorldBuilder,
    model: ModelInference | None,
    write_sensor_frame: Callable[[SensorFrame], None] | None = None,
    *,
    drain_on_close: bool = False,
):
    """Run capture in the background and optionally drain the recorder on close."""
    stop_capture = asyncio.Event() if drain_on_close else None

    async def capture() -> None:
        try:
            await run_capture(frames, write_sensor_frame, viewer=receiver, builder=builder, model=model,
                              stop_capture=stop_capture)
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


def run_viewer(viewer: Viewer, frames: AsyncIterable[SensorFrame], builder: WorldBuilder,
               model: ModelInference | None, write_sensor_frame: Callable[[SensorFrame], None] | None = None) -> None:
    with capture_worker(viewer, frames, builder, model, write_sensor_frame):
        viewer.run()


def run_web_viewer(builder: WorldBuilder, model: ModelInference | None) -> None:
    """Configure stored playback and start the live capture pipeline only on demand."""
    initial = ViewerPlayback(None, "", 0)

    def load_nuscenes():
        return load_nuscenes_dataset(config.NUSCENES_ROOT, version=config.NUSCENES_VERSION)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-loader") as loader, ExitStack() as live_worker:
        selection = ModelSelection(loader, config.WEIGHTS_ROOT, model)
        active_feed: WebPreview | None = None
        recorder: WebcamRecorder | None = None

        def live_feed(_source: str) -> WebPreview | None:
            return active_feed

        def stop_live_feed(_source: str) -> None:
            nonlocal active_feed
            if recorder is not None:
                raise ValueError("Stop recording before leaving Live sensors")
            if active_feed is not None:
                live_worker.close()
                active_feed = None

        def start_live_feed(_source: str) -> None:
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
                feed, live_sensor_frames(), builder, selection, new_recorder.write_sensor_frame, drain_on_close=True,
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
                start_live_feed("live")

        viewer = WebViewer(initial, config.NUSCENES_SCENE, start_frame=config.START_FRAME, port=config.WEB_PORT,
                           max_range_m=builder.max_range_m, fps=config.FPS, recordings_root=config.RECORDINGS_ROOT,
                           mode=config.WEB_SOURCE, load_nuscenes=load_nuscenes, live_feed=live_feed,
                           start_live_feed=start_live_feed, stop_live_feed=stop_live_feed,
                           start_recording=start_recording, stop_recording=stop_recording,
                           is_recording=lambda: recorder is not None, model_selection=selection)
        run_viewer(viewer, initial.sensor_frames(), builder, selection)


def main(*, model: ModelInference | None = None) -> None:
    """Start the configured application. Sensor and model selection happen in the browser."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("Startup %s | nuScenes %s (%s) | Recordings %s | Weights %s",
                 config.STARTUP, config.NUSCENES_ROOT, config.NUSCENES_VERSION,
                 config.RECORDINGS_ROOT, config.WEIGHTS_ROOT)
    builder = WorldBuilder(grid_range_m=config.GRID_RANGE_M, cell_size_m=config.CELL_SIZE_M)
    if config.STARTUP == "synthetic":
        run_synthetic_demo()
        return
    if config.STARTUP in ("capture_live", "capture_nuscenes"):
        if config.CAPTURE_COUNT is not None and config.CAPTURE_COUNT < 1:
            raise ValueError("CAPTURE_COUNT must be positive")
        asyncio.run(run_capture_without_viewer(builder=builder, model=model))
        return

    if config.LIDAR_STRIDE < 1 or config.FPS <= 0:
        raise ValueError("LIDAR_STRIDE and FPS must be positive")
    builder = replace(builder, max_range_m=config.MAX_RANGE_M, lidar_stride=config.LIDAR_STRIDE)
    if config.STARTUP == "web":
        if not 0 <= config.WEB_PORT <= 65535:
            raise ValueError("WEB_PORT (WORLD_MODEL_PORT) must be between 0 and 65535")
        if config.WEB_SOURCE not in ("replay", "nuscenes", "live"):
            raise ValueError("WEB_SOURCE must be replay, nuscenes or live")
        run_web_viewer(builder, model)
        return
    if config.STARTUP != "matplotlib":
        raise ValueError(f"Unknown STARTUP: {config.STARTUP!r}")
    dataset = load_nuscenes_dataset(config.NUSCENES_ROOT, version=config.NUSCENES_VERSION)
    scene = config.NUSCENES_SCENE
    playback = ViewerPlayback(dataset, scene, scene_frame_count(dataset, scene))
    viewer = MatplotlibViewer(playback, playback.total_frames, start_frame=config.START_FRAME,
                              max_range_m=builder.max_range_m, fps=config.FPS)
    run_viewer(viewer, playback.sensor_frames(), builder, model, write_sensor_frame=log_sensor_frame)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Run without arguments. Use world_model/config.py and the website controls.")
    main()
