"""Translate exploration controls into requests for stored sensor frames."""
import asyncio
import queue
from dataclasses import replace

from world_model.adapters import read_sensor_frame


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

    def request_frame(self, index):
        if not self.closed:
            self._replace_request(index)

    def _replace_request(self, index):
        try:
            self.requests.get_nowait()
        except queue.Empty:
            pass
        self.requests.put_nowait(index)

    async def sensor_frames(self):
        """Yield requested frames to the capture publisher."""
        while True:
            try:
                index = self.requests.get_nowait()
            except queue.Empty:
                await asyncio.sleep(.02)
                continue
            if index is None:
                return
            frame = await asyncio.to_thread(read_sensor_frame, self.dataset, self.scene, index)
            self.frame_indices[frame.frame_id] = index
            yield frame

    def receive_scene(self, scene):
        index = self.frame_indices[scene.title]
        title = f"{self.scene}  |  frame {index + 1}/{self.total_frames}  ({scene.title[:8]})"
        self.results.put((index, replace(scene, title=title), None))

    def report_error(self, error):
        self.closed = True
        self.results.put((None, None, str(error)))

    def close(self):
        self.closed = True
        self._replace_request(None)
