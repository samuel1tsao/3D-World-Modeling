"""Camera pose and pinhole geometry."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .pose import Pose


@dataclass(frozen=True)
class Camera:
    """A sensor camera drawn in the scene with a pinhole frustum."""

    pose: Pose
    horizontal_fov_deg: float = 60.0
    aspect_ratio: float = 16 / 9
    label: str = "Camera"

    def __post_init__(self):
        if not 0 < self.horizontal_fov_deg < 180:
            raise ValueError("Horizontal field of view must be between 0 and 180 degrees")
        if not np.isfinite(self.aspect_ratio) or self.aspect_ratio <= 0:
            raise ValueError("Camera aspect ratio must be finite and positive")

    def frustum_corners_m(self, distance_m: float) -> NDArray[np.float64]:
        """Return the four corners of the far plane in loop order."""
        if not np.isfinite(distance_m) or distance_m <= 0:
            raise ValueError("Frustum distance must be finite and positive")
        center = self.pose.position_m + distance_m * self.pose.direction
        half_width = distance_m * np.tan(np.deg2rad(self.horizontal_fov_deg / 2))
        right = np.cross(self.pose.direction, self.pose.up) * half_width
        up = self.pose.up * (half_width / self.aspect_ratio)
        return np.array([center - right + up, center + right + up,
                         center + right - up, center - right - up])
