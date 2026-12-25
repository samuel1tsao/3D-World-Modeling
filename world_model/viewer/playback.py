"""Translate exploration controls into requests for stored sensor frames."""
import asyncio
import queue
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from itertools import count

from world_model import Scene
from world_model.adapters import SensorFrame, read_sensor_frame
from world_model.adapters.sensor_frames import resolve_scene


class ViewerPlayback:
    """Provide requested dataset frames and receive their processed scenes."""

    def __init__(self, dataset, scene, total_frames):
        self.dataset = dataset
        self.scene = scene
        self.total_frames = total_frames
        self.requests = queue.Queue(maxsize=1)
        self.results = queue.SimpleQueue()
        self.frame_indices = {}
        self.closed = False
        self._request_ids = count(1)
        self._loaded_request: tuple[SensorFrame, int] | None = None

    def time_bounds_us(self) -> tuple[int, int]:
        """Read the first and last sample times without loading any sensor files."""
        scene = resolve_scene(self.dataset, self.scene)
        first = self.dataset.get("sample", scene["first_sample_token"])
        last = self.dataset.get("sample", scene["last_sample_token"])
        return first["timestamp"], last["timestamp"]

    def request_frame(self, index, *, source: "ViewerPlayback | None" = None,
                      report_error: Callable[[int, Exception], None] | None = None) -> int:
        source = source if source is not None else self
        request_id = next(self._request_ids)
        if not self.closed:
            self._replace_request((source.dataset, source.scene, index, request_id, report_error))
        return request_id

    def request_id_for(self, frame: SensorFrame) -> int | None:
        loaded = self._loaded_request
        return loaded[1] if loaded is not None and loaded[0] is frame else None

    def _replace_request(self, request):
        try:
            self.requests.get_nowait()
        except queue.Empty:
            pass
        self.requests.put_nowait(request)

    async def sensor_frames(self) -> AsyncIterator[SensorFrame]:
        """Yield requested frames to the capture publisher."""
        while True:
            try:
                request = self.requests.get_nowait()
            except queue.Empty:
                await asyncio.sleep(.02)
                continue
            if request is None:
                return
            dataset, scene, index, request_id, report_error = request
            try:
                frame = await asyncio.to_thread(read_sensor_frame, dataset, scene, index)
            except Exception as error:
                if report_error is None:
                    raise
                report_error(request_id, error)
                continue
            self.frame_indices[frame.frame_id] = index
            self._loaded_request = (frame, request_id)
            yield frame

    def receive_scene(self, scene: Scene, processing_ms: float | None = None) -> None:
        index = self.frame_indices[scene.frame_id]
        title = f"{self.scene}  |  frame {index + 1}/{self.total_frames}  ({scene.frame_id[:8]})"
        if processing_ms is not None:
            title += f"  |  Processing {processing_ms:.1f} ms"
        self.results.put((index, replace(scene, title=title), None))

    def report_error(self, error):
        self.closed = True
        self.results.put((None, None, str(error)))

    def close(self):
        self.closed = True
        self._replace_request(None)
