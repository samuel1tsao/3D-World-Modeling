"""Front-camera detections with relative depth scores."""
from collections.abc import Callable, Iterable

import numpy as np

from world_model.adapters import SensorFrame

from .interface import ImageDetection, Predictions


class YoloDepthAnything:
    def __init__(self, detect_with_depth: Callable[[np.ndarray], Iterable[ImageDetection]]):
        self.detect_with_depth = detect_with_depth

    def predict(self, frame: SensorFrame) -> Predictions:
        detections = self.detect_with_depth(frame.image_rgb)
        # Relative depth alone cannot place a box in rig coordinates in meters.
        return Predictions(frame.frame_id, "yolo-depth-anything", image_detections=tuple(detections))
