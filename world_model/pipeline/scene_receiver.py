"""Receive completed scenes and pipeline termination on the capture thread."""

from typing import Protocol

from world_model import Scene
from world_model.adapters import SensorFrame


class SceneReceiver(Protocol):
    def receive_scene(self, scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        """Hand off a matched pair from the capture thread without waiting for rendering."""
        ...

    def finish(self, error: Exception | None = None) -> None:
        """Notify the UI that capture ended or failed, leaving the last scene available."""
        ...
