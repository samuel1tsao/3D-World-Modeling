"""Locate front-camera detections with measured LiDAR points."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from world_model import PointCloud, Scene
from world_model.adapters import SensorFrame
from world_model.geometry.transforms import project_points


@dataclass(frozen=True)
class ImageDetection:
    category: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]
    relative_depth: float | None = None


class YoloLidar:
    def __init__(self, detect_with_depth: Callable[[np.ndarray], Iterable[ImageDetection]]):
        self.detect = detect_with_depth

    def predict(self, frame: SensorFrame) -> Scene | None:
        detections = self.detect(frame.image_rgb)
        # Relative depth has no metre scale. Use only measured LiDAR returns
        # inside the central half of each detection, leaving the rest unknown.
        points = frame.lidar_points_xyz_m
        pixels, _ = project_points(points, frame)
        selected = np.zeros(len(points), dtype=bool)
        u, v = pixels.T
        for detection in detections:
            left, top, right, bottom = detection.box_xyxy
            dx, dy = (right - left) / 4, (bottom - top) / 4
            selected |= ((u >= left + dx) & (u < right - dx)
                         & (v >= top + dy) & (v < bottom - dy))
        if not selected.any():
            return None
        hits = PointCloud(points[selected], label="Occupied points")
        return Scene(frame_id=frame.frame_id, points=(hits,))


def load_yolo_depth(weights: Path) -> YoloLidar:
    """Only the 2D detections are needed. LiDAR supplies metric depth."""
    from PIL import Image
    from ultralytics import YOLO

    detector_file = weights / "yolo11n.pt"
    if not detector_file.is_file():
        raise SystemExit(f"Missing YOLO weights: {detector_file}")
    detector = YOLO(str(detector_file))

    def detect(image: np.ndarray) -> Iterable[ImageDetection]:
        result = detector.predict(Image.fromarray(image), verbose=False)[0]
        for left, top, right, bottom, confidence, category in result.boxes.data.cpu().tolist():
            yield ImageDetection(result.names[int(category)], confidence, (left, top, right, bottom))

    return YoloLidar(detect)
