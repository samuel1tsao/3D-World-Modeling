"""Common lifecycle for a viewer configured by the application."""

from typing import Protocol

from world_model import Scene
from world_model.adapters import SensorFrame


class Viewer(Protocol):
    """Run a viewer until it closes, then release its resources and return.

    Constructing a viewer must not start consumers or open a window. The
    application configures its data source and any background work before run.
    """

    def receive_scene(self, scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        """Hand off a matched pair from the capture thread without waiting for rendering."""
        ...

    def finish(self, error: Exception | None = None) -> None:
        """Notify the UI that capture ended or failed, leaving the last scene available."""
        ...

    def run(self) -> None:
        """Display data until the user closes or stops the viewer."""
        ...
