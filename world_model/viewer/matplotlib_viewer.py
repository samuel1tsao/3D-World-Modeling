"""Display capture results on the Matplotlib UI thread."""

import matplotlib.pyplot as plt

from world_model import Scene
from world_model.adapters import SensorFrame

from .playback import ViewerPlayback
from .viewer import SceneViewer


class MatplotlibViewer:
    """Display scenes while the application's playback thread runs."""

    def __init__(
        self,
        playback: ViewerPlayback,
        total_frames: int,
        *,
        start_frame: int,
        max_range_m: float | None,
        fps: float,
    ) -> None:
        self.playback = playback
        self.total_frames = total_frames
        self.start_frame = start_frame
        self.max_range_m = max_range_m
        self.fps = fps

    def receive_scene(self, scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        self.playback.receive_scene(scene, processing_ms)

    def finish(self, error: Exception | None = None) -> None:
        if error is not None:
            self.playback.report_error(error)

    def run(self) -> None:
        try:
            SceneViewer(self.playback, self.total_frames, start_frame=self.start_frame,
                        max_range_m=self.max_range_m, fps=self.fps)
            plt.show(block=True)
        finally:
            self.playback.close()
