"""Inspect a nuScenes recording frame by frame in the 3D world model."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from world_model import Box3D, Camera, PointCloud, Pose, Scene
from world_model.adapters import load_nuscenes_dataset, scene_frame_count
from world_model.adapters.sensor_frames import read_sensor_frame, read_frame_annotations
from world_model.adapters.nuscenes import scene_from_sensor_frame
from world_model.sensor_stream import FrameQueue, FrameWorker, FrameConsumer
from world_model.rendering import BoxStyle, CameraStyle, PointStyle, draw_scene
from world_model.rendering.matplotlib import MatplotlibDrawingBackend
from world_model.viewer import SceneViewer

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


def create_nuscenes_viewer(
    dataset,
    scene_name: str,
    *,
    start_frame: int = 0,
    include_annotations: bool = True,
    max_range_m: float | None = 45.0,
    lidar_stride: int = 4,
    fps: float = 2.0,
):
    """Build an interactive frame-by-frame 3D Matplotlib viewer for a nuScenes scene."""
    total_frames = scene_frame_count(dataset, scene_name)
    if not 0 <= start_frame < total_frames:
        raise IndexError(f"Frame {start_frame} is outside {scene_name!r} (0..{total_frames - 1})")

    frame_queue = FrameQueue()
    frame_worker = FrameWorker(frame_queue)
    selected = {"index": start_frame}

    def process_frame(frame):
        annotations = read_frame_annotations(dataset, scene_name, frame.frame_id) if include_annotations else None
        return scene_from_sensor_frame(frame, annotations, max_range_m=max_range_m,
                                       lidar_stride=lidar_stride,
                                       title=f"{scene_name}  |  frame {selected['index'] + 1}/{total_frames}  ({frame.frame_id[:8]})")

    consumer = FrameConsumer(frame_queue, process_frame)

    def get_scene(index: int) -> Scene:
        selected["index"] = index
        frame = read_sensor_frame(dataset, scene_name, index)
        frame_worker.submit_frame(frame, force=True)
        return asyncio.run(consumer.consume_one())

    viewer = SceneViewer(get_scene, total_frames, start_frame, max_range_m, fps)
    return viewer.fig, viewer.ax


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="View a nuScenes recording frame by frame in 3D.")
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.synthetic:
        run_synthetic_demo()
        return

    dataset = load_nuscenes_dataset(args.data_root, version=args.version)
    if args.list_scenes:
        for record in dataset.scene:
            print(f"{record['name']}  ({record['nbr_samples']} frames)  -  {record['description']}")
        return

    max_range_m = None if args.max_range <= 0 else args.max_range
    create_nuscenes_viewer(
        dataset,
        args.scene,
        start_frame=args.frame,
        include_annotations=not args.no_annotations,
        max_range_m=max_range_m,
        lidar_stride=args.lidar_stride,
        fps=args.fps,
    )
    plt.show()


if __name__ == "__main__":
    main()
