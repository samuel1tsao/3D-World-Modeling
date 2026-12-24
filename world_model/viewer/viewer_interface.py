"""Common lifecycle for a viewer configured by the application."""

from typing import Protocol


class Viewer(Protocol):
    """Run a viewer until it closes, then release its resources and return.

    Constructing a viewer must not start consumers or open a window. The
    application configures its data source and any background work before run.
    """

    def run(self) -> None:
        """Display data until the user closes or stops the viewer."""
        ...
