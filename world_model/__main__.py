"""Inspect a nuScenes recording frame by frame in the 3D world model."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import threading
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, aclosing, contextmanager
from dataclasses import replace
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from world_model import Box3D, Camera, PointCloud, Pose, Scene
from world_model.adapters import SensorFrame, load_nuscenes_dataset, scene_frame_count
from world_model.models import BEVFormer, ModelInference
from world_model.models.consumer import ModelConsumer
from world_model.models.selection import ModelSelection
from world_model.pipeline.publisher import publish_sensor_frames
from world_model.pipeline.pubsub import FrameBus
from world_model.recording.consumer import write_sensor_frames
from world_model.recording.frame_log import log_sensor_frame
from world_model.recording.recorder import RECORDING_VERSION, NuScenesRecorder, completed_recordings, latest_recording
from world_model.recording.webcam_recorder import WebcamRecorder
from world_model.rendering import BoxStyle, CameraStyle, PointStyle, draw_scene
from world_model.rendering.matplotlib import MatplotlibDrawingBackend
from world_model.sensors import live_source
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.mock_source import mock_sensor_readings
from world_model.sensors.nuscenes_source import read_nuscenes_frames
from world_model.sensors.sensor_reading import SensorReading
from world_model.viewer import ViewerPlayback
from world_model.viewer.web_viewer import WebViewer
from world_model.viewer.viewer_interface import SceneReceiver, Viewer
from world_model.viewer.matplotlib_viewer import MatplotlibViewer
from world_model.viewer.web_preview import WebPreview
from world_model.world.builder import WorldBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Run defaults. Command-line options override these for one run.
DEFAULT_MODE = "viewer"  # "viewer" opens nuScenes. "nuscenes" records. "replay" opens a saved run.
CAPTURE_SOURCES = ("nuscenes", "live")

# nuScenes input
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "nuscenes"
DEFAULT_VERSION = "v1.0-mini"
DEFAULT_SCENE = "scene-0061"  # Scene name or token

# Model inference and world building
DEFAULT_MODEL = "ground_truth"  # Annotation-only preset. Other options: "none", "yolo_depth", "yolo_depth_baseline", "yolo_lidar", "bevformer"
WEB_MODEL_OPTIONS = {
    "none": "None",
    "yolo_depth_baseline": "YOLO + Depth Anything (pretrained)",
    "yolo_depth": "YOLO + Depth Anything (fine-tuned)",
    "yolo_lidar": "YOLO + LiDAR (requires LiDAR)",
}
DEFAULT_BUILDER = WorldBuilder(grid_range_m=50.0, cell_size_m=0.25)
BEVFORMER_BACKEND: Callable[[SensorFrame], Iterable[Box3D]] | None = None
WEIGHTS_ROOT = PROJECT_ROOT / "data" / "weights"
# Fine-tuned on nuScenes outside this repo, then copied in: a YOLO file and a Hugging Face model folder.
NUSCENES_YOLO_WEIGHTS = WEIGHTS_ROOT / "yolo11n_nuscenes.pt"
NUSCENES_DEPTH_WEIGHTS = WEIGHTS_ROOT / "depth_anything_v2_metric_outdoor_small_nuscenes"

# Viewer
DEFAULT_START_FRAME = 0  # Zero-based keyframe index
DEFAULT_MAX_RANGE_M = 45.0  # 0 disables cropping
DEFAULT_LIDAR_STRIDE = 4  # Keep every Nth point
DEFAULT_FPS = 2.0

# Capture
DEFAULT_COUNT: int | None = None  # None captures continuously in live mode or reads the whole nuScenes scene.
RECORDING_ROOT = PROJECT_ROOT / "recorder"
DEFAULT_RECORD_TO: Path | None = None  # None creates a timestamped folder for nuScenes.
DEFAULT_REPLAY_FROM = RECORDING_ROOT  # Latest completed recording, or append / "YYYY_MM_DD_HHMMSS" to pin one.
DEFAULT_RECORDER_CAPACITY = 100  # Queued frames, also used by the viewer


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    latest_replay = object()
    parser = argparse.ArgumentParser(
        description=f"Run the 3D world model or capture sensor frames (default mode: {DEFAULT_MODE}).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--viewer", dest="mode", action="store_const", const="viewer", help="Explore nuScenes")
    mode.add_argument("--replay", nargs="?", type=Path, metavar="FOLDER", const=latest_replay,
                      help="View a recording folder (omit FOLDER for the latest completed capture)")
    mode.add_argument("--list-scenes", dest="mode", action="store_const", const="list-scenes",
                      help="List available scenes in the dataset and exit")
    mode.add_argument("--synthetic", dest="mode", action="store_const", const="synthetic",
                      help="Show the simple synthetic scene instead of nuScenes")
    mode.add_argument("--capture", dest="mode", choices=CAPTURE_SOURCES,
                      help="Run the background recorder and world processor")
    parser.set_defaults(mode=DEFAULT_MODE)

    parser.add_argument("--scene", default=DEFAULT_SCENE, help="nuScenes scene name or token (default: %(default)s)")
    parser.add_argument("--frame", type=int, default=DEFAULT_START_FRAME, help="Starting keyframe index (default: %(default)s)")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Path to nuScenes dataset root")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="nuScenes dataset version (default: %(default)s)")
    parser.add_argument("--model", choices=("ground_truth", *WEB_MODEL_OPTIONS, "bevformer"),
                        help="Initial model (web default: none)")
    parser.add_argument("--annotations", action=argparse.BooleanOptionalAction,
                        help="Show dataset labels independently of inference (default: on except for --model none)")
    parser.add_argument("--max-range", type=float, default=DEFAULT_MAX_RANGE_M,
                        help="Horizontal crop radius in meters (0 = no crop, default: %(default)s)")
    parser.add_argument("--lidar-stride", type=int, default=DEFAULT_LIDAR_STRIDE,
                        help="Keep every Nth LiDAR point (default: %(default)s)")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="Playback frames per second (default: %(default)s)")
    parser.add_argument("--web", action="store_true", help="Serve replay or live preview in a browser")
    parser.add_argument("--web-port", type=int, default=8765, help="Local browser port (default: %(default)s)")
    parser.add_argument("--recordings-root", type=Path, default=None, help="Folder containing completed recordings")
    parser.add_argument("--record", action="store_true", help="Save terminal live capture to the recordings root")
    parser.add_argument("--record-to", type=Path, help="New directory for a nuScenes capture")
    parser.add_argument("--count", type=int, help="Maximum number of frames in a capture")
    args = parser.parse_args(argv)
    args.model = args.model or ("none" if args.web else DEFAULT_MODEL)
    if args.annotations is None:
        args.annotations = args.model != "none"
    # Preserve the original annotation-only command without creating a model.
    if args.model == "ground_truth":
        args.model = "none"
    replay_default = args.recordings_root or DEFAULT_REPLAY_FROM
    args.recordings_root = args.recordings_root or RECORDING_ROOT
    if args.replay is not None:
        args.mode = "replay"
        if args.replay is latest_replay:
            args.replay = args.recordings_root
    elif args.mode == "replay":
        args.replay = replay_default
    elif args.mode in CAPTURE_SOURCES:
        if args.record_to is None:
            args.record_to = DEFAULT_RECORD_TO
        if args.count is None:
            args.count = DEFAULT_COUNT
    elif args.mode not in ("viewer", "synthetic", "list-scenes"):
        parser.error(f"Unknown DEFAULT_MODE: {args.mode!r}")
    return args


def select_inference_model(name: str) -> ModelInference | None:
    """Select the inference implementation and load any required weights once."""
    if name == "none":
        return None
    if name == "yolo_lidar":
        from world_model.models.yolo_depth import load_yolo_lidar
        return load_yolo_lidar(WEIGHTS_ROOT)
    if name == "yolo_depth_baseline":
        # Camera only: pretrained YOLO for objects and pretrained metric Depth Anything for distance.
        from world_model.models.yolo_depth import load_yolo_metric_depth
        return load_yolo_metric_depth(WEIGHTS_ROOT / "yolo11n.pt")
    if name == "yolo_depth":
        # Camera only, same as the baseline, with both models fine-tuned on nuScenes.
        from world_model.models.yolo_depth import load_yolo_metric_depth
        if not NUSCENES_DEPTH_WEIGHTS.is_dir():
            # Checked here because a missing folder would otherwise be looked up on the Hugging Face Hub.
            raise SystemExit(f"Missing fine-tuned depth weights: {NUSCENES_DEPTH_WEIGHTS}")
        return load_yolo_metric_depth(NUSCENES_YOLO_WEIGHTS, NUSCENES_DEPTH_WEIGHTS)
    if name == "bevformer":
        if BEVFORMER_BACKEND is None:
            raise SystemExit("Set BEVFORMER_BACKEND to a calibrated rig-box predictor in __main__.py.")
        return BEVFormer(BEVFORMER_BACKEND)
    raise SystemExit(f"Unknown model: {name}")


async def run_capture(
    sensor_frames: AsyncIterable[SensorFrame],
    write_sensor_frame: Callable[[SensorFrame], None] | None = None,
    handle_scene: Callable[[Scene], None] | None = None,
    *,
    viewer: SceneReceiver | None = None,
    recorder_capacity: int = DEFAULT_RECORDER_CAPACITY,
    stop_capture: asyncio.Event | None = None,
    builder: WorldBuilder = DEFAULT_BUILDER,
    model: ModelInference | None = None,
    model_selection: ModelSelection | None = None,
) -> int:
    """Publish once. Only subscribe a recorder when the caller supplies a writer."""
    bus = FrameBus()
    model_subscription = bus.subscribe("model", capacity=1, overflow="drop_oldest")
    model_consumer = ModelConsumer(model=model, builder=builder, model_selection=model_selection)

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


async def run_capture_command(args: argparse.Namespace, *, builder: WorldBuilder, model: ModelInference | None) -> None:
    """Connect the selected source to the capture consumers."""
    def handle_scene(scene: Scene) -> None:
        grid = scene.occupancy_grid
        print("World updated", scene.frame_id, "occupied cells", grid.occupied.sum() if grid else "unavailable")

    if args.mode != "nuscenes":
        if args.record_to is not None:
            raise SystemExit("Use --record with --recordings-root for live recordings")
        webcam_recorder = WebcamRecorder(args.recordings_root) if args.record else None
        write_frame = log_sensor_frame
        if webcam_recorder is not None:
            print("Recording webcam to", webcam_recorder.output, flush=True)
            write_frame = webcam_recorder.write_sensor_frame
        await run_capture(live_sensor_frames(args.count), write_frame, handle_scene, model=model, builder=builder)
        if webcam_recorder is not None:
            await asyncio.to_thread(webcam_recorder.finish)
            print(f'Replay with python -m world_model --replay "{webcam_recorder.output}"')
        return

    dataset = load_nuscenes_dataset(args.data_root, version=args.version)
    frames = read_nuscenes_frames(dataset, args.scene, args.count)
    recorder = NuScenesRecorder(args.record_to, source_dataset=dataset, source_scene=args.scene,
                                recording_root=args.recordings_root)
    if recorder.output is not None:
        print("Recording", args.scene, "to", recorder.output, flush=True)
    skipped = await run_capture(frames, recorder.write_sensor_frame, handle_scene, model=model, builder=builder)
    await asyncio.to_thread(recorder.finish)
    if recorder.output is not None:
        print("Recorded", len(recorder.samples), "frames in", recorder.output)
        print(f'Replay with python -m world_model --replay "{recorder.output}"')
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
    model_selection: ModelSelection | None = None,
):
    """Run capture in the background and optionally drain the recorder on close."""
    stop_capture = asyncio.Event() if drain_on_close else None

    async def capture() -> None:
        try:
            await run_capture(frames, write_sensor_frame, viewer=receiver, builder=builder, model=model,
                              stop_capture=stop_capture, model_selection=model_selection)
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
               model: ModelInference | None, write_sensor_frame: Callable[[SensorFrame], None] | None = None,
               *, model_selection: ModelSelection | None = None) -> None:
    with capture_worker(viewer, frames, builder, model, write_sensor_frame, model_selection=model_selection):
        viewer.run()


def run_web_viewer(args: argparse.Namespace, builder: WorldBuilder, model: ModelInference | None) -> None:
    """Configure stored playback and start the live capture pipeline only on demand."""
    mode = "nuscenes" if args.mode == "viewer" else args.mode
    nuscenes_scene = args.scene
    initial = ViewerPlayback(None, "", 0)
    if mode == "replay":
        uses_library = args.replay.resolve() == args.recordings_root.resolve()
        if not uses_library or completed_recordings(args.recordings_root):
            dataset = open_dataset(args)
            initial = ViewerPlayback(dataset, args.scene, scene_frame_count(dataset, args.scene))

    def load_nuscenes():
        return load_nuscenes_dataset(args.data_root, version=args.version)

    model_options = dict(WEB_MODEL_OPTIONS)
    if BEVFORMER_BACKEND is not None:
        model_options["bevformer"] = "BEVFormer"

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-loader") as loader, ExitStack() as live_worker:
        model_selection = ModelSelection(model_options, select_inference_model, loader, args.model, model)
        active_source: str | None = None
        active_feed: WebPreview | None = None
        recorder: WebcamRecorder | None = None

        def live_feed(source: str) -> WebPreview | None:
            return active_feed if active_source == source else None

        def stop_live_feed(source: str) -> None:
            nonlocal active_source, active_feed
            if active_source != source:
                return
            if recorder is not None:
                raise ValueError("Stop recording before leaving Live sensors")
            live_worker.close()
            active_source = None
            active_feed = None

        def start_live_feed(source: str) -> None:
            nonlocal active_source, active_feed
            if active_source == source and active_feed is not None:
                return
            if active_source is not None:
                stop_live_feed(active_source)
            frames = (assemble_sensor_frames(mock_sensor_readings(None)) if source == "mock"
                      else live_sensor_frames(args.count))
            feed = WebPreview()
            live_worker.enter_context(capture_worker(feed, frames, builder, None, model_selection=model_selection))
            active_source, active_feed = source, feed

        def start_recording() -> None:
            nonlocal active_feed, recorder
            if recorder is not None:
                raise ValueError("A recording is already active")
            if active_source != "live" or active_feed is None or active_feed.snapshot().ended:
                raise ValueError("Start the live camera before recording")
            new_recorder = WebcamRecorder(args.recordings_root)
            live_worker.close()
            feed = WebPreview()
            live_worker.enter_context(capture_worker(
                feed, live_sensor_frames(), builder, None, new_recorder.write_sensor_frame, drain_on_close=True,
                model_selection=model_selection,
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

        viewer = WebViewer(initial, nuscenes_scene, start_frame=args.frame, port=args.web_port,
                           max_range_m=builder.max_range_m, fps=args.fps, recordings_root=args.recordings_root,
                           mode=mode, load_nuscenes=load_nuscenes, live_feed=live_feed,
                           start_live_feed=start_live_feed, stop_live_feed=stop_live_feed,
                           start_recording=start_recording, stop_recording=stop_recording,
                           is_recording=lambda: recorder is not None, model_selection=model_selection)
        run_viewer(viewer, initial.sensor_frames(), builder, None,
                   write_sensor_frame=log_sensor_frame if args.mode == "viewer" else None,
                   model_selection=model_selection)


def main(argv: list[str] | None = None, *, model: ModelInference | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.web and args.mode not in ("replay", "live", "viewer"):
        raise SystemExit("--web requires --viewer, --replay or --capture live")
    if args.web and not 0 <= args.web_port <= 65535:
        raise SystemExit("--web-port must be between 0 and 65535")
    if args.count is not None and args.count < 1:
        raise ValueError("--count must be positive")
    if args.record and (args.mode != "live" or args.web or args.count is None):
        raise SystemExit("--record requires terminal --capture live with a finite --count")
    if args.record_to is not None and args.mode not in CAPTURE_SOURCES:
        raise ValueError("--record-to requires --capture")
    if args.mode not in ("synthetic", "list-scenes"):
        if model is None:
            model = select_inference_model(args.model)
        print("Mode", args.mode, "model", type(model).__name__ if model else "none",
              "annotations", "if available" if args.annotations else "off", flush=True)
        if args.mode in ("viewer", "nuscenes"):
            print("Input", args.data_root, args.version, args.scene, flush=True)
    builder = replace(DEFAULT_BUILDER, include_annotations=args.annotations)
    if (args.web or args.mode in ("viewer", "replay")) and args.lidar_stride < 1:
        raise ValueError("LiDAR stride must be positive")
    if args.mode in CAPTURE_SOURCES and not args.web:
        try:
            asyncio.run(run_capture_command(args, builder=builder, model=model))
        except OSError as exc:
            raise SystemExit(str(exc)) from exc
        return
    if args.mode == "synthetic":
        run_synthetic_demo()
        return

    max_range_m = None if args.max_range <= 0 else args.max_range
    builder = replace(builder, max_range_m=max_range_m, lidar_stride=args.lidar_stride)
    if args.web:
        if args.record_to is not None:
            raise SystemExit("Live web preview cannot write recordings")
        run_web_viewer(args, builder, model)
        return
    dataset = open_dataset(args)
    if args.mode == "list-scenes":
        for record in dataset.scene:
            print(f"{record['name']}  ({record['nbr_samples']} frames)  -  {record['description']}")
        return
    playback = ViewerPlayback(dataset, args.scene, scene_frame_count(dataset, args.scene))
    frames = playback.sensor_frames()
    viewer = MatplotlibViewer(playback, playback.total_frames, start_frame=args.frame,
                              max_range_m=max_range_m, fps=args.fps)
    # Keep the existing terminal frame summaries during dataset exploration.
    run_viewer(viewer, frames, builder, model, write_sensor_frame=log_sensor_frame if args.mode == "viewer" else None)


def open_dataset(args: argparse.Namespace):
    """Resolve the selected dataset and the single scene stored in a recording."""
    if args.mode == "replay":
        try:
            folder = args.replay.resolve()
            if folder == args.recordings_root.resolve():
                folder = latest_recording(folder)
            dataset = load_nuscenes_dataset(folder, version=RECORDING_VERSION)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        if len(dataset.scene) != 1:
            raise SystemExit(f"Expected a single recorded scene in {folder}")
        args.scene = dataset.scene[0]["name"]
        print("Replaying", args.scene, "from", folder, "(recording disabled)", flush=True)
    else:
        dataset = load_nuscenes_dataset(args.data_root, version=args.version)
    return dataset


if __name__ == "__main__":
    main()
