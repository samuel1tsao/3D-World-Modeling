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
    request_id: int | None = None
    ended: bool = False
    error: str | None = None


class WebPreview:
    """Replace the previous pair atomically. Slow browsers never queue frames."""

    def __init__(self) -> None:
        self._ready = threading.Condition()
        self._snapshot = PreviewSnapshot()

    def receive_scene(self, scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        self.update(scene, frame, processing_ms, request_id=None)

    def update(self, scene: Scene, frame: SensorFrame, processing_ms: float, request_id: int | None) -> None:
        with self._ready:
            previous_id = self._snapshot.request_id
            if previous_id is not None and request_id is not None and request_id < previous_id:
                return
            self._snapshot = PreviewSnapshot(self._snapshot.sequence + 1, time.monotonic(),
                                             (scene, frame), processing_ms, request_id)
            self._ready.notify_all()

    def fail_request(self, request_id: int, error: Exception) -> None:
        with self._ready:
            self._snapshot = PreviewSnapshot(sequence=self._snapshot.sequence + 1,
                                             request_id=request_id, error=str(error))
            self._ready.notify_all()

    def finish(self, error: Exception | None = None) -> None:
        with self._ready:
            self._snapshot = replace(self._snapshot, ended=True, error=str(error) if error is not None else None)
            self._ready.notify_all()

    def snapshot(self) -> PreviewSnapshot:
        with self._ready:
            return self._snapshot

    def wait_for_frame(self, request_id: int, after: int) -> PreviewSnapshot:
        """Only the replay HTTP thread waits. Ignore late results from earlier seeks."""
        with self._ready:
            ready = self._ready.wait_for(
                lambda: self._snapshot.ended or
                (self._snapshot.sequence > after and self._snapshot.request_id == request_id),
                timeout=30,
            )
            if not ready:
                raise TimeoutError("Timed out waiting for the requested frame")
            if self._snapshot.ended:
                raise OSError(self._snapshot.error or "Playback ended")
            if self._snapshot.error is not None:
                raise OSError(self._snapshot.error)
            return self._snapshot
