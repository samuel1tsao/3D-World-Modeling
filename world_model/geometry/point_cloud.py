"""World-space point layers with optional per-point RGB."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PointCloud:
    xyz_m: ArrayLike
    label: str = "Points"
    rgb: ArrayLike | None = None
    sensor: str | None = None

    def __post_init__(self):
        xyz = np.asarray(self.xyz_m, dtype=float)
        if xyz.shape == (0,):
            xyz = xyz.reshape(0, 3)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Point cloud must be an (N, 3) array")
        valid = np.isfinite(xyz).all(axis=1)
        if self.rgb is not None:
            rgb = np.asarray(self.rgb, dtype=float)
            if rgb.shape != xyz.shape or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)):
                raise ValueError("Point RGB must match XYZ shape with values between zero and one")
            rgb = rgb[valid]
            rgb.setflags(write=False)
            object.__setattr__(self, "rgb", rgb)
        xyz = xyz[valid]
        xyz.setflags(write=False)
        object.__setattr__(self, "xyz_m", xyz)

    def within_range(self, radius_m: float) -> "PointCloud":
        visible = np.linalg.norm(self.xyz_m[:, :2], axis=1) <= radius_m
        rgb = self.rgb[visible] if self.rgb is not None else None
        return PointCloud(self.xyz_m[visible], self.label, rgb, self.sensor)
