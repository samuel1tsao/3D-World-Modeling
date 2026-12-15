"""World-space bounding boxes."""

from typing import ClassVar

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .pose import _vector


@dataclass(frozen=True)
class Box3D:
    """Eight corners forming two corresponding four-vertex loops."""

    EDGES: ClassVar = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
                       (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))

    corners_m: ArrayLike
    label: str = "Box"
    name: str = ""

    def __post_init__(self):
        corners = np.array(self.corners_m, dtype=float, copy=True)
        if corners.shape != (8, 3) or not np.isfinite(corners).all():
            raise ValueError("Box corners must be a finite (8, 3) array")
        corners.setflags(write=False)
        object.__setattr__(self, "corners_m", corners)

    @classmethod
    def from_center(cls, center_m: ArrayLike, size_xyz_m: ArrayLike, yaw_deg: float = 0, *,
                    label: str = "Box", name: str = ""):
        """Build a box with local XYZ dimensions and yaw about scene +Z."""
        center = _vector(center_m, "Box center")
        size = _vector(size_xyz_m, "Box size")
        if np.any(size <= 0):
            raise ValueError("Box dimensions must be positive")
        signs = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
        ])
        radians = np.deg2rad(yaw_deg)
        cosine, sine = np.cos(radians), np.sin(radians)
        rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
        return cls((signs * size / 2) @ rotation.T + center, label=label, name=name)
