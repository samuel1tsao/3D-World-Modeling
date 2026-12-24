"""Inference returns geometry in the same vehicle coordinates as the sensors."""
from threading import Lock
from typing import Protocol

from world_model import Scene
from world_model.adapters import SensorFrame


class ModelInference(Protocol):
    def predict(self, frame: SensorFrame) -> Scene | None:
        """Return only predicted geometry in rig metres with this frame ID, or None."""
        ...


class SharedInference:
    """Serialize calls when live preview and playback share one configured model."""

    def __init__(self, model: ModelInference) -> None:
        self.model = model
        self.lock = Lock()

    def predict(self, frame: SensorFrame) -> Scene | None:
        with self.lock:
            return self.model.predict(frame)
