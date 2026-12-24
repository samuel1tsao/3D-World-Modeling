"""Open the Matplotlib viewer and manage its playback thread."""

import threading

import matplotlib.pyplot as plt

from .playback import ViewerPlayback
from .viewer import SceneViewer


class MatplotlibViewer:
    """Display scenes while the application's playback thread runs."""

    def __init__(
        self,
        playback: ViewerPlayback,
        total_frames: int,
        capture_thread: threading.Thread,
        *,
        start_frame: int,
        max_range_m: float | None,
        fps: float,
    ) -> None:
        self.playback = playback
        self.total_frames = total_frames
        self.capture_thread = capture_thread
        self.start_frame = start_frame
        self.max_range_m = max_range_m
        self.fps = fps

    def run(self) -> None:
        """Open on the calling thread and drain playback when the window closes."""
        SceneViewer(self.playback, self.total_frames, start_frame=self.start_frame,
                    max_range_m=self.max_range_m, fps=self.fps)
        # The caller configures the capture thread. Start it only after the viewer exists.
        self.capture_thread.start()
        try:
            plt.show(block=True)
        finally:
            self.playback.close()
            self.capture_thread.join()
