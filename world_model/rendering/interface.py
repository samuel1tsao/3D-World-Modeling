"""Backend-neutral drawing operations."""

from dataclasses import dataclass
from typing import Protocol, TypeVar

from world_model.geometry import Box3D, Camera, PointCloud, Pose

DrawingResult = TypeVar("DrawingResult", covariant=True)


@dataclass(frozen=True)
class BoxStyle:
    color: str | None = None


@dataclass(frozen=True)
class PointStyle:
    color: str | None = None
    size: float = 8.0


@dataclass(frozen=True)
class CameraStyle:
    color: str = "#176b93"
    frustum_distance_m: float = 15.0


class DrawingBackend(Protocol[DrawingResult]):
    """Draw one frame between begin and finish calls."""

    def begin(self, *, title: str, pov: Pose | None = None) -> None: ...
    def draw_box(self, box: Box3D, *, style: BoxStyle) -> None: ...
    def draw_points(self, cloud: PointCloud, *, style: PointStyle) -> None: ...
    def draw_camera(self, camera: Camera, *, style: CameraStyle) -> None: ...
    def finish(self) -> DrawingResult: ...
