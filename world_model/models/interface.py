"""Inference returns geometry in the same vehicle coordinates as the sensors."""
from typing import Protocol

from world_model import Scene
from world_model.adapters import SensorFrame


class ModelInference(Protocol):
    def predict(self, frame: SensorFrame) -> Scene | None:
        """Return only predicted geometry in rig metres with this frame ID, or None."""
        ...
