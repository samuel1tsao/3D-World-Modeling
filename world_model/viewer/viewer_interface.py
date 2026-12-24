"""Common lifecycle for a viewer configured by the application."""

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


class Viewer(SceneReceiver, Protocol):
    """Display scenes. The application owns background capture."""

    def run(self) -> None:
        """Display data until the user closes or stops the viewer."""
        ...
