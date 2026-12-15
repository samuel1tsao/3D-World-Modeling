"""Inspect a nuScenes recording frame by frame in the 3D world model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

from world_model import Box3D, Camera, PointCloud, Pose, Scene
from world_model.adapters import load_nuscenes_dataset, load_nuscenes_frame, scene_frame_count
from world_model.rendering import BoxStyle, CameraStyle, PointStyle, draw_scene
from world_model.rendering.matplotlib import MatplotlibDrawingBackend

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "nuscenes"
DEFAULT_VERSION = "v1.0-mini"
DEFAULT_SCENE = "scene-0061"

NUSCENES_BOX_STYLES = {
    "vehicle.car": BoxStyle(color="#9141a1"),
    "vehicle.truck": BoxStyle(color="#6a3d9a"),
    "vehicle.bus.rigid": BoxStyle(color="#386cb0"),
    "vehicle.bus.bendy": BoxStyle(color="#386cb0"),
    "vehicle.construction": BoxStyle(color="#b15928"),
    "vehicle.trailer": BoxStyle(color="#5e4fa2"),
    "vehicle.bicycle": BoxStyle(color="#1b9e77"),
    "vehicle.motorcycle": BoxStyle(color="#1b9e77"),
    "human.pedestrian.adult": BoxStyle(color="#d95f02"),
    "human.pedestrian.child": BoxStyle(color="#e7298a"),
    "human.pedestrian.construction_worker": BoxStyle(color="#e6ab02"),
    "movable_object.barrier": BoxStyle(color="#7570b3"),
    "movable_object.trafficcone": BoxStyle(color="#e66101"),
    "movable_object.pushable_pullable": BoxStyle(color="#666666"),
}
NUSCENES_POINT_STYLES = {
    "LiDAR returns": PointStyle(color="#477663", size=3.0),
    "Radar detections": PointStyle(color="#be3048", size=24.0),
}
NUSCENES_CAMERA_STYLES = {
    "Front camera": CameraStyle(color="#176b93", frustum_distance_m=20.0),
}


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

    # Keep consistent world bounds across frames so the 3D scene doesn't jump while stepping.
    span = max_range_m if max_range_m is not None else 60.0
    limits = ((-span, span), (-span, span), (-2.0, 12.0))
    initial_pov = Pose([-span * 0.7, -span * 0.35, span * 0.45], [span * 0.7, span * 0.35, -span * 0.35])

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_axes([0.04, 0.13, 0.92, 0.77], projection="3d", proj_type="persp")
    backend = MatplotlibDrawingBackend(axis=ax, limits=limits, preserve_view=True)

    cache: dict[int, Scene] = {}
    state = {"frame": start_frame, "playing": False, "updating_slider": False}

    def get_scene(index: int) -> Scene:
        if index not in cache:
            cache[index] = load_nuscenes_frame(
                dataset,
                scene_name,
                index,
                include_annotations=include_annotations,
                max_range_m=max_range_m,
                lidar_stride=lidar_stride,
            )
        return cache[index]

    def render_frame(index: int) -> None:
        index = int(index) % total_frames
        state["frame"] = index
        scene = get_scene(index)
        draw_scene(
            scene,
            backend,
            pov=initial_pov,
            box_styles=NUSCENES_BOX_STYLES,
            point_styles=NUSCENES_POINT_STYLES,
            camera_styles=NUSCENES_CAMERA_STYLES,
        )
        if int(slider.val) != index:
            state["updating_slider"] = True
            slider.set_val(index)
            state["updating_slider"] = False
        fig.canvas.draw_idle()

    # Interactive controls along the bottom of the window
    slider_ax = fig.add_axes([0.14, 0.065, 0.72, 0.03])
    slider = Slider(slider_ax, "Frame", 0, total_frames - 1, valinit=start_frame, valstep=1, valfmt="%0.0f")

    prev_ax = fig.add_axes([0.33, 0.015, 0.10, 0.038])
    play_ax = fig.add_axes([0.45, 0.015, 0.12, 0.038])
    next_ax = fig.add_axes([0.59, 0.015, 0.10, 0.038])
    prev_btn = Button(prev_ax, "< Prev")
    play_btn = Button(play_ax, "Play")
    next_btn = Button(next_ax, "Next >")

    timer = fig.canvas.new_timer(interval=max(50, int(1000 / max(fps, 0.1))))

    def on_timer() -> None:
        if state["playing"]:
            render_frame(state["frame"] + 1)

    timer.add_callback(on_timer)

    def toggle_play(_event=None) -> None:
        state["playing"] = not state["playing"]
        play_btn.label.set_text("Pause" if state["playing"] else "Play")
        if state["playing"]:
            timer.start()
        else:
            timer.stop()
        fig.canvas.draw_idle()

    def on_slider(val: float) -> None:
        if not state["updating_slider"]:
            render_frame(int(val))

    def on_key(event) -> None:
        if event.key in ("right", "d"):
            render_frame(state["frame"] + 1)
        elif event.key in ("left", "a"):
            render_frame(state["frame"] - 1)
        elif event.key == " ":
            toggle_play()

    slider.on_changed(on_slider)
    prev_btn.on_clicked(lambda _event: render_frame(state["frame"] - 1))
    next_btn.on_clicked(lambda _event: render_frame(state["frame"] + 1))
    play_btn.on_clicked(toggle_play)
    fig.canvas.mpl_connect("key_press_event", on_key)

    # Keep widget and timer references alive on the figure.
    fig._viewer_controls = (slider, prev_btn, play_btn, next_btn, timer, render_frame)  # type: ignore[attr-defined]
    fig.text(0.5, 0.965, "Left / Right: step frame   |   Space: play / pause   |   Drag: orbit 3D view",
             ha="center", fontsize=8.5, color="#555555")

    render_frame(start_frame)
    return fig, ax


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
