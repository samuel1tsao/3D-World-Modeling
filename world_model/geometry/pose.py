"""World-space position and orientation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector(value: ArrayLike, name: str) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite coordinates")
    return vector


@dataclass(frozen=True)
class Pose:
    """Position and orientation in scene coordinates. Up sets the roll."""

    position_m: ArrayLike
    direction: ArrayLike
    up: ArrayLike | None = None

    def __post_init__(self):
        position = _vector(self.position_m, "Position")
        forward = _vector(self.direction, "Direction")
        length = np.linalg.norm(forward)
        if not np.isfinite(length) or length == 0:
            raise ValueError("Direction must have a finite, nonzero length")
        forward = forward / length
        up = self.up
        if up is None:
            up = (0, 1, 0) if abs(forward[2]) > 0.99 else (0, 0, 1)
        up = _vector(up, "Up")
        up = up - np.dot(up, forward) * forward
        length = np.linalg.norm(up)
        if not np.isfinite(length) or length < 1e-12:
            raise ValueError("Up must define a plane with the viewing direction")
        for name, vector in (("position_m", position), ("direction", forward), ("up", up / length)):
            vector = vector.copy()
            vector.setflags(write=False)
            object.__setattr__(self, name, vector)
