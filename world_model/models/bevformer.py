"""Adapter for a BEVFormer backend producing boxes in rig coordinates."""
from collections.abc import Callable, Iterable

from world_model import Box3D, Scene
from world_model.adapters import SensorFrame


class BEVFormer:
    def __init__(self, predict_rig_boxes: Callable[[SensorFrame], Iterable[Box3D]]):
        self.predict_rig_boxes = predict_rig_boxes

    def predict(self, frame: SensorFrame) -> Scene:
        # The backend must supply the calibrated camera views its checkpoint expects.
        boxes = tuple(self.predict_rig_boxes(frame))
        return Scene(frame_id=frame.frame_id, boxes=boxes)
