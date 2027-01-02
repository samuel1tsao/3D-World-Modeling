"""Project predicted points and boxes onto the horizontal plane."""
import cv2
import numpy as np

from world_model import Scene
from world_model.geometry.occupancy_grid import OccupancyGrid


def rasterize(predictions: Scene, range_m: float, resolution_m: float) -> OccupancyGrid:
    """Mark predicted points and cells centred inside projected boxes."""
    if not (0 < range_m < np.inf and 0 < resolution_m < np.inf):
        raise ValueError("Grid range and resolution must be finite and positive")
    size = round(2 * range_m / resolution_m)
    if size <= 0 or not np.isclose(size * resolution_m, 2 * range_m):
        raise ValueError("Grid width must be a positive multiple of cell size")

    occupied = np.zeros((size, size), dtype=bool)
    for cloud in predictions.points:
        indices = np.floor((cloud.xyz_m[:, :2] + range_m) / resolution_m).astype(int)
        valid = ((indices >= 0) & (indices < size)).all(axis=1)
        rows, columns = indices[valid].T
        occupied[rows, columns] = True

    centres = (np.arange(size) + 0.5) * resolution_m - range_m
    for box in predictions.boxes:
        # Project all eight corners so tilted boxes and nuScenes ordering both work.
        hull = cv2.convexHull(box.corners_m[:, :2].astype(np.float32)).reshape(-1, 2)
        if len(hull) < 3:
            continue
        x0, y0 = np.searchsorted(centres, hull.min(axis=0))
        x1, y1 = np.searchsorted(centres, hull.max(axis=0), side="right")
        if x0 == x1 or y0 == y1:
            continue
        x, y = centres[x0:x1, None], centres[None, y0:y1]
        inside = np.ones((x1 - x0, y1 - y0), dtype=bool)
        # The convex hull is counterclockwise. Interior points lie left of every edge.
        for (ax, ay), (bx, by) in zip(hull, np.roll(hull, -1, axis=0)):
            inside &= (bx - ax) * (y - ay) >= (by - ay) * (x - ax)
        occupied[x0:x1, y0:y1] |= inside
    occupied.setflags(write=False)
    return OccupancyGrid(occupied, resolution_m, range_m)
