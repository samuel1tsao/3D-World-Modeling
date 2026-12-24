"""Inspect a nuScenes recording frame by frame in the 3D world model."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import threading
from collections.abc import AsyncIterable, Callable, Iterable
from dataclasses import replace
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from world_model import Box3D, Camera, PointCloud, Pose, Scene
from world_model.adapters import SensorFrame, load_nuscenes_dataset, read_sensor_frame, scene_frame_count
from world_model.models import BEVFormer, GroundTruth, ModelInference
from world_model.models.consumer import ModelConsumer
from world_model.pipeline.publisher import publish_sensor_frames
from world_model.pipeline.pubsub import FrameBus
from world_model.recording.consumer import write_sensor_frames
from world_model.recording.recorder import RECORDING_VERSION, NuScenesRecorder, latest_recording
from world_model.rendering import BoxStyle, CameraStyle, PointStyle, draw_scene
from world_model.rendering.matplotlib import MatplotlibDrawingBackend
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.live_source import read_live_sensor_readings
from world_model.sensors.mock_source import mock_sensor_readings
from world_model.sensors.nuscenes_source import read_nuscenes_frames
from world_model.viewer import ViewerPlayback
from world_model.viewer.viewer_interface import Viewer
from world_model.viewer.matplotlib_viewer import MatplotlibViewer
from world_model.world.builder import WorldBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Run defaults. Command-line options override these for one run.
DEFAULT_MODE = "viewer"  # "viewer" opens nuScenes. "nuscenes" records. "replay" opens a saved run.
CAPTURE_SOURCES = ("mock", "nuscenes", "live")  # Live hardware adapter pending.

# nuScenes input
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "nuscenes"
DEFAULT_VERSION = "v1.0-mini"
DEFAULT_SCENE = "scene-0061"  # Scene name or token

# Model inference and world building
DEFAULT_MODEL = "ground_truth"  # "ground_truth", "yolo_depth", "bevformer" or "none"
DEFAULT_BUILDER = WorldBuilder(grid_range_m=50.0, cell_size_m=0.25)
BEVFORMER_BACKEND: Callable[[SensorFrame], Iterable[Box3D]] | None = None
WEIGHTS_ROOT = PROJECT_ROOT / "data" / "weights"

# Viewer
DEFAULT_START_FRAME = 0  # Zero-based keyframe index
DEFAULT_MAX_RANGE_M = 45.0  # 0 disables cropping
DEFAULT_LIDAR_STRIDE = 4  # Keep every Nth point
DEFAULT_FPS = 2.0

# Capture
DEFAULT_COUNT: int | None = None  # None means one mock frame or the whole nuScenes scene.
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
    parser = argparse.ArgumentParser(
        description=f"Run the 3D world model or capture sensor frames (default mode: {DEFAULT_MODE}).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--viewer", dest="mode", action="store_const", const="viewer", help="Explore nuScenes")
    mode.add_argument("--replay", nargs="?", type=Path, metavar="FOLDER", const=RECORDING_ROOT,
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
    inference = parser.add_mutually_exclusive_group()
    inference.add_argument("--model", choices=("ground_truth", "yolo_depth", "bevformer", "none"),
                           help="Inference for world building (default: %(default)s)")
    inference.add_argument("--annotations", dest="model", action="store_const", const="ground_truth")
    inference.add_argument("--no-annotations", dest="model", action="store_const", const="none")
    parser.set_defaults(model=DEFAULT_MODEL)
    parser.add_argument("--max-range", type=float, default=DEFAULT_MAX_RANGE_M,
                        help="Horizontal crop radius in meters (0 = no crop, default: %(default)s)")
    parser.add_argument("--lidar-stride", type=int, default=DEFAULT_LIDAR_STRIDE,
                        help="Keep every Nth LiDAR point (default: %(default)s)")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="Playback frames per second (default: %(default)s)")
    parser.add_argument("--web", action="store_true", help="Open replay in a local browser instead of Matplotlib")
    parser.add_argument("--web-port", type=int, default=8765, help="Local browser replay port (default: %(default)s)")
    parser.add_argument("--record-to", type=Path, help="New directory for a nuScenes capture")
    parser.add_argument("--count", type=int, help="Maximum number of frames in a capture")
    args = parser.parse_args(argv)
    if args.replay is not None:
        args.mode = "replay"
    elif args.mode == "replay":
        args.replay = DEFAULT_REPLAY_FROM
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
    if name == "ground_truth":
        return GroundTruth()
    if name == "yolo_depth":
        from world_model.models.yolo_depth import load_yolo_depth
        return load_yolo_depth(WEIGHTS_ROOT)
    if name == "bevformer":
        if BEVFORMER_BACKEND is None:
            raise SystemExit("Set BEVFORMER_BACKEND to a calibrated rig-box predictor in __main__.py.")
        return BEVFormer(BEVFORMER_BACKEND)
    raise SystemExit(f"Unknown model: {name}")


async def run_capture(
    sensor_frames: AsyncIterable[SensorFrame],
    write_sensor_frame: Callable[[SensorFrame], None],
    handle_scene: Callable[[Scene], None],
    *,
    recorder_capacity: int = DEFAULT_RECORDER_CAPACITY,
    builder: WorldBuilder = DEFAULT_BUILDER,
    model: ModelInference | None = None,
) -> int:
    """Subscribe both consumers before publishing. Drain accepted frames on close."""
    bus = FrameBus()
    recording_subscription = bus.subscribe("recorder", capacity=recorder_capacity)
    model_subscription = bus.subscribe("model", capacity=1, overflow="drop_oldest")

    model_consumer = ModelConsumer(model=model, builder=builder)

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(write_sensor_frames(recording_subscription, write_sensor_frame))
        tasks.create_task(model_consumer.run(model_subscription, handle_scene))
        publisher = tasks.create_task(publish_sensor_frames(sensor_frames, bus))

    source_error = publisher.result()
    if source_error is not None:
        raise source_error
    return model_subscription.dropped


async def run_capture_command(args: argparse.Namespace, *, model: ModelInference | None = None) -> None:
    """Connect the selected source to the capture consumers."""
    def handle_scene(scene: Scene) -> None:
        grid = scene.occupancy_grid
        print("World updated", scene.frame_id, "occupied cells", grid.occupied.sum() if grid else "unavailable")

    dataset = None
    source_scene = None
    if args.mode == "mock":
        sensor_readings = mock_sensor_readings(args.count or 1)
        frames = assemble_sensor_frames(sensor_readings)
    elif args.mode == "nuscenes":
        dataset = load_nuscenes_dataset(args.data_root, version=args.version)
        frames = read_nuscenes_frames(dataset, args.scene, args.count)
        source_scene = args.scene
    elif args.mode == "live":
        sensor_readings = read_live_sensor_readings()
        frames = assemble_sensor_frames(sensor_readings)
    else:
        raise ValueError(f"Unknown capture source {args.mode!r}")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    recorder = NuScenesRecorder(
        args.record_to, source_dataset=dataset, source_scene=source_scene,
        recording_root=RECORDING_ROOT if args.mode == "nuscenes" else None,
    )
    if recorder.output is not None:
        print("Recording", args.scene, "to", recorder.output, flush=True)
    skipped = await run_capture(frames, recorder.write_sensor_frame, handle_scene, model=model)
    await asyncio.to_thread(recorder.finish)
    if recorder.output is not None:
        print("Recorded", len(recorder.samples), "frames in", recorder.output)
        print(f'Replay with python -m world_model --replay "{recorder.output}"')
    print("Skipped world updates", skipped)


def main(argv: list[str] | None = None, *, model: ModelInference | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.web and (args.mode != "replay" or args.model != "none" or model is not None):
        raise SystemExit("--web requires --replay and --model none")
    if args.web and not 0 <= args.web_port <= 65535:
        raise SystemExit("--web-port must be between 0 and 65535")
    if args.count is not None and args.count < 1:
        raise ValueError("--count must be positive")
    if args.record_to is not None and args.mode not in CAPTURE_SOURCES:
        raise ValueError("--record-to requires --capture")
    if args.mode not in ("synthetic", "list-scenes"):
        if model is None:
            model = select_inference_model(args.model)
        print("Mode", args.mode, "model", type(model).__name__ if model else "none", flush=True)
        if args.mode in ("viewer", "nuscenes"):
            print("Input", args.data_root, args.version, args.scene, flush=True)
    if args.mode in CAPTURE_SOURCES:
        try:
            asyncio.run(run_capture_command(args, model=model))
        except NotImplementedError as exc:
            raise SystemExit(str(exc)) from exc
        return
    if args.mode == "synthetic":
        run_synthetic_demo()
        return

    if args.mode == "replay":
        try:
            folder = args.replay.resolve()
            if folder == RECORDING_ROOT.resolve():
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
    if args.mode == "list-scenes":
        for record in dataset.scene:
            print(f"{record['name']}  ({record['nbr_samples']} frames)  -  {record['description']}")
        return

    max_range_m = None if args.max_range <= 0 else args.max_range
    total_frames = scene_frame_count(dataset, args.scene)
    if args.lidar_stride < 1:
        raise ValueError("LiDAR stride must be positive")
    builder = replace(DEFAULT_BUILDER, max_range_m=max_range_m, lidar_stride=args.lidar_stride)
    if args.web:
        from world_model.viewer.web_viewer import WebViewer

        def read_scene(index: int) -> tuple[Scene, SensorFrame]:
            """Build geometry on request and retain the source image and timestamps."""
            frame = read_sensor_frame(dataset, args.scene, index)
            return builder.build(frame, predictions=None), frame

        viewer: Viewer = WebViewer(read_scene, args.scene, total_frames, args.frame, port=args.web_port,
                                   max_range_m=max_range_m, fps=args.fps)
    else:
        # Main configures the existing capture pipeline for Matplotlib playback.
        playback = ViewerPlayback(dataset, args.scene, total_frames)
        recorder = NuScenesRecorder()

        def run_background_capture():
            try:
                asyncio.run(run_capture(
                    playback.sensor_frames(),
                    recorder.write_sensor_frame,
                    playback.receive_scene,
                    builder=builder,
                    model=model,
                ))
            except Exception as exc:
                playback.report_error(exc)

        capture_thread = threading.Thread(target=run_background_capture, name="exploration-capture")
        viewer = MatplotlibViewer(playback, total_frames, capture_thread, start_frame=args.frame,
                                  max_range_m=max_range_m, fps=args.fps)
    viewer.run()


if __name__ == "__main__":
    main()
