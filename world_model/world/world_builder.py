"""Build one display scene from the sensor frame and optional model geometry."""
import logging
from dataclasses import dataclass, replace

import numpy as np

from world_model import Scene
from world_model.adapters import SensorFrame, scene_from_sensor_frame
from .occupancy_rasterizer import rasterize


@dataclass(frozen=True)
class WorldBuilder:
    max_range_m: float | None = None
    lidar_stride: int = 1
    grid_range_m: float = 50.0
    cell_size_m: float = 0.25
    include_annotations: bool = True

    def build(self, frame: SensorFrame, predictions: Scene | None) -> Scene:
        annotations = frame.annotations if self.include_annotations else None
        if annotations is not None and annotations.frame_id != frame.frame_id:
            logging.getLogger(__name__).warning("Ignoring mismatched annotations for %s", frame.frame_id)
            annotations = None
        sensors = scene_from_sensor_frame(
            frame, annotations, max_range_m=self.max_range_m, lidar_stride=self.lidar_stride,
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

        return replace(
            sensors,
            boxes=boxes,
            points=sensors.points + points,
            occupancy_grid=grid,
        )
