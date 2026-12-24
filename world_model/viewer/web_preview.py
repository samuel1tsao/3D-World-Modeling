"""Hand off the latest complete display frame from capture to the HTTP thread."""

import threading
import time
from dataclasses import dataclass, replace

from world_model import Scene
from world_model.adapters import SensorFrame


@dataclass(frozen=True)
class PreviewSnapshot:
    sequence: int = 0
    received: float | None = None
    latest: tuple[Scene, SensorFrame] | None = None
    processing_ms: float = 0
    index: int | None = None
    ended: bool = False
    error: str | None = None


class WebPreview:
    """Replace the previous pair atomically. Slow browsers never queue frames."""

    def __init__(self) -> None:
        self._ready = threading.Condition()
        self._snapshot = PreviewSnapshot()

    def update(self, scene: Scene, frame: SensorFrame, processing_ms: float, index: int | None) -> None:
        with self._ready:
            self._snapshot = PreviewSnapshot(self._snapshot.sequence + 1, time.monotonic(),
                                             (scene, frame), processing_ms, index)
            self._ready.notify_all()

    def finish(self, error: str | None = None) -> None:
        with self._ready:
            self._snapshot = replace(self._snapshot, ended=True, error=error)
            self._ready.notify_all()

    def snapshot(self) -> PreviewSnapshot:
        with self._ready:
            return self._snapshot

    def wait_for_frame(self, index: int, after: int) -> PreviewSnapshot:
        """Only the replay HTTP thread waits. Ignore late results from earlier seeks."""
        with self._ready:
            ready = self._ready.wait_for(
                lambda: self._snapshot.ended or
                (self._snapshot.sequence > after and self._snapshot.index == index),
                timeout=30,
            )
            if not ready:
                raise TimeoutError(f"Timed out waiting for frame {index}")
            if self._snapshot.ended:
                raise OSError(self._snapshot.error or "Playback ended")
            return self._snapshot
