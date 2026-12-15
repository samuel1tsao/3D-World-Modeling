"""Geometry grouped in a shared world coordinate frame."""

from dataclasses import dataclass

from .box import Box3D
from .camera import Camera
from .point_cloud import PointCloud


@dataclass(frozen=True)
class Scene:
    boxes: tuple[Box3D, ...] = ()
    points: tuple[PointCloud, ...] = ()
    cameras: tuple[Camera, ...] = ()
    title: str = "3D sensor scene"
