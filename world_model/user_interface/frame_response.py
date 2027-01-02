"""Convert a matched scene and sensor frame into the browser's image and top-view layers."""
import base64

import numpy as np

from world_model import Box3D, Scene
from world_model.adapters import SensorFrame


def box_edges_xy(boxes: tuple[Box3D, ...]) -> list:
    """Project each rig-frame box onto the top view."""
    return [[box.corners_m[[a, b], :2].tolist() for a, b in box.EDGES] for box in boxes]


def frame_response(display_scene: Scene, frame: SensorFrame, processing_ms: float,
                   max_range_m: float | None) -> dict:
    # Sensor layers precede any model point clouds in WorldBuilder.
    lidar, radar = display_scene.points[:2]
    grid = display_scene.occupancy_grid
    ground_truth = display_scene.ground_truth_boxes
    occupied = []
    if grid is not None:
        occupied = ((np.argwhere(grid.occupied) + .5) * grid.resolution_m - grid.range_m).tolist()
    return {
        "frame_id": display_scene.frame_id,
        "timestamps": frame.capture_timestamps_us,
        "image_mime": f"image/{frame.camera_image.encoding}",
        "image": base64.b64encode(frame.camera_image.data).decode("ascii"),
        "lidar": lidar.xyz_m[:, :2].tolist(), "radar": radar.xyz_m[:, :2].tolist(),
        "processing_ms": processing_ms, "occupied": occupied,
        "cell_size": grid.resolution_m if grid is not None else None,
        "boxes": box_edges_xy(display_scene.boxes),
        "ground_truth_boxes": box_edges_xy(ground_truth) if ground_truth is not None else None,
        "range": max_range_m,
    }
