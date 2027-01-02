"""Coordinate website frame requests with the background pipeline."""
import asyncio
import queue
from collections.abc import AsyncIterator, Callable
from itertools import count

from world_model.adapters import SensorFrame
from world_model.sensors.recorded_scene_reader import RecordedScene


class FrameRequests:
    """Pass the latest website selection to the pipeline and match its result by frame identity."""

    def __init__(self):
        self._requests = queue.Queue(maxsize=1)
        self.closed = False
        self._request_ids = count(1)
        self._loaded_request: tuple[SensorFrame, int] | None = None

    def request_frame(self, scene: RecordedScene, index: int, *,
                      report_error: Callable[[int, Exception], None] | None = None) -> int:
        """Queue a specific scene and index together so switching scenes cannot redirect a read."""
        request_id = next(self._request_ids)
        if not self.closed:
            self._replace_request((scene, index, request_id, report_error))
        return request_id

    def request_id_for(self, frame: SensorFrame) -> int | None:
        loaded = self._loaded_request
        return loaded[1] if loaded is not None and loaded[0] is frame else None

    def _replace_request(self, request):
        try:
            self._requests.get_nowait()
        except queue.Empty:
            pass
        self._requests.put_nowait(request)

    async def sensor_frames(self) -> AsyncIterator[SensorFrame]:
        """Yield requested frames to the capture publisher."""
        while True:
            try:
                request = self._requests.get_nowait()
            except queue.Empty:
                await asyncio.sleep(.02)
                continue
            if request is None:
                return
            scene, index, request_id, report_error = request
            try:
                frame = await scene.read_frame(index)
            except Exception as error:
                if report_error is None:
                    raise
                report_error(request_id, error)
                continue
            self._loaded_request = (frame, request_id)
            yield frame

    def close(self) -> None:
        self.closed = True
        self._replace_request(None)
