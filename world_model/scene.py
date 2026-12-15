"""Geometry grouped in a shared world coordinate frame."""

from dataclasses import dataclass

from .geometry import Box3D, Camera, PointCloud


@dataclass(frozen=True)
class Scene:
    boxes: tuple[Box3D, ...] = ()
    points: tuple[PointCloud, ...] = ()
    cameras: tuple[Camera, ...] = ()
    title: str = "3D sensor scene"
