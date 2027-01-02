"""Top-down occupancy in vehicle coordinates."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OccupancyGrid:
    """Rows increase forward (+X), columns left (+Y)."""
    occupied: np.ndarray  # False means unknown, never inferred free space.
    resolution_m: float
    range_m: float
