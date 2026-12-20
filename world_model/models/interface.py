"""One sensor frame enters a model and one set of predictions comes back."""
from dataclasses import dataclass
from typing import Protocol

from world_model import Box3D
from world_model.adapters import SensorFrame


@dataclass(frozen=True)
class ImageDetection:
    category: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]
    relative_depth: float


@dataclass(frozen=True)
class Predictions:
    frame_id: str
    model_name: str
    image_detections: tuple[ImageDetection, ...] = ()
    boxes_in_rig: tuple[Box3D, ...] = ()


class PredictionModel(Protocol):
    def predict(self, frame: SensorFrame) -> Predictions:
        """Run synchronously on the inference consumer's worker thread."""
        ...
