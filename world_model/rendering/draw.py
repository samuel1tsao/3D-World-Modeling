"""Draw a world scene through an arbitrary backend."""

from collections.abc import Mapping
from typing import TypeVar

from world_model.geometry import Pose, Scene

from .interface import BoxStyle, CameraStyle, DrawingBackend, PointStyle

Result = TypeVar("Result")


def draw_scene(
    scene: Scene,
    backend: DrawingBackend[Result],
    *,
    pov: Pose | None = None,
    box_styles: Mapping[str, BoxStyle] | None = None,
    point_styles: Mapping[str, PointStyle] | None = None,
    camera_styles: Mapping[str, CameraStyle] | None = None,
) -> Result:
    """Draw all scene objects with optional styles keyed by label."""
    boxes = box_styles or {}
    points = point_styles or {}
    cameras = camera_styles or {}
    default_box, default_points, default_camera = BoxStyle(), PointStyle(), CameraStyle()

    backend.begin(title=scene.title, pov=pov)
    for cloud in scene.points:
        backend.draw_points(cloud, style=points.get(cloud.label, default_points))
    for box in (scene.ground_truth_boxes or ()) + scene.boxes:
        backend.draw_box(box, style=boxes.get(box.label, default_box))
    for camera in scene.cameras:
        backend.draw_camera(camera, style=cameras.get(camera.label, default_camera))
    return backend.finish()
