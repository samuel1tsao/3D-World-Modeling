"""Reference inference using labels already attached to the frame."""

from world_model import Scene
from world_model.adapters import SensorFrame


class GroundTruth:
    def predict(self, frame: SensorFrame) -> Scene | None:
        labels = frame.annotations
        if labels is None or labels.objects is None:
            return None
        if labels.frame_id != frame.frame_id:
            raise ValueError("Annotations belong to a different frame")
        return Scene(frame_id=frame.frame_id, boxes=labels.boxes())
