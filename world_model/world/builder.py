"""Build one display scene from the sensor frame and optional model geometry."""
from dataclasses import dataclass

import numpy as np

from world_model import Scene
from world_model.adapters import SensorFrame, scene_from_sensor_frame
from .occupancy import rasterize


@dataclass(frozen=True)
class WorldBuilder:
    max_range_m: float | None = None
    lidar_stride: int = 1
    grid_range_m: float = 50.0
    cell_size_m: float = 0.25

    def build(self, frame: SensorFrame, predictions: Scene | None) -> Scene:
        sensors = scene_from_sensor_frame(
            frame, max_range_m=self.max_range_m, lidar_stride=self.lidar_stride,
        )
        if predictions is None:
            return sensors

        # Compute occupancy before adding raw sensor returns or cropping for display.
        grid = rasterize(predictions, self.grid_range_m, self.cell_size_m)
        boxes, points = predictions.boxes, predictions.points
        if self.max_range_m is not None:
            boxes = tuple(box for box in boxes
                          if np.linalg.norm(box.corners_m.mean(axis=0)[:2]) <= self.max_range_m)
            points = tuple(cloud.within_range(self.max_range_m) for cloud in points)

        return Scene(
            frame_id=frame.frame_id,
            title=sensors.title,
            cameras=sensors.cameras,
            boxes=boxes,
            points=sensors.points + points,
            occupancy_grid=grid,
        )
