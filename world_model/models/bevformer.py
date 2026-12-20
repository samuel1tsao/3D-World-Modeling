"""Adapter for a BEVFormer backend producing boxes in rig coordinates."""
from collections.abc import Callable, Iterable

from world_model import Box3D
from world_model.adapters import SensorFrame

from .interface import Predictions


class BEVFormer:
    def __init__(self, predict_rig_boxes: Callable[[SensorFrame], Iterable[Box3D]]):
        self.predict_rig_boxes = predict_rig_boxes

    def predict(self, frame: SensorFrame) -> Predictions:
        # The backend must supply the calibrated camera views its checkpoint expects.
        boxes = self.predict_rig_boxes(frame)
        return Predictions(frame.frame_id, "bevformer", boxes_in_rig=tuple(boxes))
