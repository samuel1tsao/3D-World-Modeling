"""Bridge Matplotlib controls to the background capture pipeline."""
import asyncio
import queue
import threading
from dataclasses import replace

from world_model.adapters import read_sensor_frame
from world_model.sensors.recording import NuScenesRecorder


class ViewerPlayback:
    """Load requested frames through the shared recorder and world consumers."""

    def __init__(self, dataset, scene, total_frames, run_capture, build_scene):
        self.dataset = dataset
        self.scene = scene
        self.total_frames = total_frames
        self.run_capture = run_capture
        self.build_scene = build_scene
        self.requests = queue.Queue(maxsize=1)
        self.results = queue.SimpleQueue()
        self.frame_indices = {}
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="viewer-capture", daemon=True)
        self.thread.start()

    def request_frame(self, index):
        if self.closed:
            return
        self._replace_request(index)

    def _replace_request(self, index):
        try:
            self.requests.get_nowait()
        except queue.Empty:
            pass
        self.requests.put_nowait(index)

    async def _sensor_frames(self):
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

    def _handle_scene(self, scene):
        index = self.frame_indices[scene.title]
        title = f"{self.scene}  |  frame {index + 1}/{self.total_frames}  ({scene.title[:8]})"
        self.results.put((index, replace(scene, title=title), None))

    def _run(self):
        try:
            recorder = NuScenesRecorder()
            asyncio.run(self.run_capture(
                self._sensor_frames(), recorder.write_sensor_frame, self._handle_scene,
                build_scene=self.build_scene,
            ))
        except Exception as exc:
            self.results.put((None, None, str(exc)))
        finally:
            self.closed = True

    def close(self):
        self.closed = True
        if self.thread.is_alive():
            self._replace_request(None)
