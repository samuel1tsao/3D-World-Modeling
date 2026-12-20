"""Inspect a nuScenes recording frame by frame in the 3D world model."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import threading
from collections.abc import AsyncIterable, Callable
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from world_model import Box3D, Camera, PointCloud, Pose, Scene
from world_model.adapters import load_nuscenes_dataset, scene_frame_count
from world_model.adapters.sensor_frames import read_frame_annotations
from world_model.adapters.nuscenes import scene_from_sensor_frame
from world_model.sensor_stream import mock_sensor_readings
from world_model.pubsub import FrameBus
from world_model.models import PredictionModel, Predictions
from world_model.models.consumer import run_model_inference
from world_model.sensors.consumers import write_sensor_frames, update_world_from_sensor_frames
from world_model.sensors.publisher import publish_sensor_frames
from world_model.adapters import SensorFrame
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.live_source import read_live_sensor_readings
from world_model.sensors.nuscenes_source import read_nuscenes_frames
from world_model.sensors.recording import NuScenesRecorder
from world_model.rendering import BoxStyle, CameraStyle, PointStyle, draw_scene
from world_model.rendering.matplotlib import MatplotlibDrawingBackend
from world_model.viewer import SceneViewer
from world_model.viewer_playback import ViewerPlayback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "nuscenes"
DEFAULT_VERSION = "v1.0-mini"
DEFAULT_SCENE = "scene-0061"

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
    parser = argparse.ArgumentParser(description="Run the 3D world model or capture sensor frames.")
    parser.add_argument("--scene", default=DEFAULT_SCENE, help=f"nuScenes scene name or token (default: {DEFAULT_SCENE})")
    parser.add_argument("--frame", type=int, default=0, help="Starting keyframe index (default: 0)")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Path to nuScenes dataset root")
    parser.add_argument("--version", default=DEFAULT_VERSION, help=f"nuScenes dataset version (default: {DEFAULT_VERSION})")
    parser.add_argument("--no-annotations", action="store_true", help="Display raw sensor data without ground-truth boxes")
    parser.add_argument("--max-range", type=float, default=45.0,
                        help="Crop points and boxes within this horizontal radius in meters (0 = no crop, default: 45)")
    parser.add_argument("--lidar-stride", type=int, default=4,
                        help="Keep every Nth LiDAR point for smoother 3D interaction (default: 4)")
    parser.add_argument("--fps", type=float, default=2.0, help="Playback frames per second (default: 2.0)")
    parser.add_argument("--list-scenes", action="store_true", help="List available scenes in the dataset and exit")
    parser.add_argument("--synthetic", action="store_true", help="Show the simple synthetic scene instead of nuScenes")
    parser.add_argument("--capture", choices=("mock", "nuscenes", "live"),
                        help="Run the background recorder and world processor")
    parser.add_argument("--record-to", type=Path, help="New directory for a nuScenes capture")
    parser.add_argument("--count", type=int, help="Maximum number of frames in a capture")
    return parser.parse_args(argv)


async def run_capture(
    sensor_frames: AsyncIterable[SensorFrame],
    write_sensor_frame: Callable[[SensorFrame], None],
    handle_scene: Callable[[Scene], None],
    *,
    recorder_capacity: int = 100,
    build_scene: Callable[[SensorFrame], Scene] = scene_from_sensor_frame,
    model: PredictionModel | None = None,
    handle_predictions: Callable[[Predictions], None] | None = None,
) -> int:
    """Set up the bus, start the consumers and publish frames until the source ends."""
    bus = FrameBus()
    recording_subscription = bus.subscribe("recorder", capacity=recorder_capacity)
    world_subscription = bus.subscribe("world", capacity=1, overflow="drop_oldest")

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(write_sensor_frames(recording_subscription, write_sensor_frame))
        tasks.create_task(update_world_from_sensor_frames(
            world_subscription, handle_scene, build_scene=build_scene,
        ))
        if model is not None:
            inference_subscription = bus.subscribe("inference", capacity=1, overflow="drop_oldest")
            tasks.create_task(run_model_inference(inference_subscription, model, handle_predictions))

        publisher = tasks.create_task(publish_sensor_frames(sensor_frames, bus))

    source_error = publisher.result()
    if source_error is not None:
        raise source_error
    return world_subscription.dropped


async def run_capture_command(args: argparse.Namespace, *, model: PredictionModel | None = None) -> None:
    """Connect the selected source to the capture consumers."""
    def handle_scene(scene: Scene) -> None:
        print("World updated", scene.title)

    dataset = None
    source_scene = None
    if args.capture == "mock":
        sensor_readings = mock_sensor_readings(args.count or 1)
        frames = assemble_sensor_frames(sensor_readings)
    elif args.capture == "nuscenes":
        dataset = load_nuscenes_dataset(args.data_root, version=args.version)
        frames = read_nuscenes_frames(dataset, args.scene, args.count)
        source_scene = args.scene
    elif args.capture == "live":
        sensor_readings = read_live_sensor_readings()
        frames = assemble_sensor_frames(sensor_readings)
    else:
        raise ValueError(f"Unknown capture source {args.capture!r}")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    recorder = NuScenesRecorder(args.record_to, source_dataset=dataset, source_scene=source_scene)
    skipped = await run_capture(frames, recorder.write_sensor_frame, handle_scene, model=model)
    await asyncio.to_thread(recorder.finish)
    if args.record_to is not None:
        print("Recorded", len(recorder.samples), "frames in", args.record_to)
    print("Skipped world updates", skipped)


def main(argv: list[str] | None = None, *, model: PredictionModel | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.count is not None and args.count < 1:
        raise ValueError("--count must be positive")
    if args.record_to is not None and not args.capture:
        raise ValueError("--record-to requires --capture")
    if args.capture:
        try:
            asyncio.run(run_capture_command(args, model=model))
        except NotImplementedError as exc:
            raise SystemExit(str(exc)) from exc
        return
    if args.synthetic:
        run_synthetic_demo()
        return

    dataset = load_nuscenes_dataset(args.data_root, version=args.version)
    if args.list_scenes:
        for record in dataset.scene:
            print(f"{record['name']}  ({record['nbr_samples']} frames)  -  {record['description']}")
        return

    max_range_m = None if args.max_range <= 0 else args.max_range
    total_frames = scene_frame_count(dataset, args.scene)
    playback = ViewerPlayback(dataset, args.scene, total_frames)
    SceneViewer(playback, total_frames, start_frame=args.frame, max_range_m=max_range_m, fps=args.fps)

    def build_scene(frame: SensorFrame) -> Scene:
        annotations = None
        if not args.no_annotations:
            annotations = read_frame_annotations(dataset, args.scene, frame.frame_id)
        return scene_from_sensor_frame(
            frame, annotations, max_range_m=max_range_m, lidar_stride=args.lidar_stride,
        )

    recorder = NuScenesRecorder()

    def run_background_capture():
        try:
            asyncio.run(run_capture(
                playback.sensor_frames(),
                recorder.write_sensor_frame,
                playback.receive_scene,
                build_scene=build_scene,
                model=model,
            ))
        except Exception as exc:
            playback.report_error(exc)

    # Matplotlib owns the main thread. The capture loop drains after the window closes.
    capture_thread = threading.Thread(target=run_background_capture, name="exploration-capture")
    capture_thread.start()
    try:
        plt.show(block=True)
    finally:
        playback.close()
        capture_thread.join()


if __name__ == "__main__":
    main()
