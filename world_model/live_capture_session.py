"""Own the live camera pipeline from the first preview to application shutdown."""
from contextlib import ExitStack
from pathlib import Path

from world_model.models import ModelInference
from world_model.pipeline.frame_pipeline import start_frame_pipeline_in_thread
from world_model.recording.webcam_recorder import WebcamRecorder
from world_model.sensors.live_sensor_frame_stream import live_sensor_frames
from world_model.user_interface.web_preview import WebPreview
from world_model.world.world_builder import WorldBuilder


class LiveCaptureSession:
    """The HTTP thread changes the session. The pipeline thread updates its preview."""

    def __init__(self, builder: WorldBuilder, model: ModelInference, *,
                 recordings_root: Path, recording_interval_s: float):
        self._builder = builder
        self._model = model
        self._recordings_root = recordings_root
        self._recording_interval_s = recording_interval_s
        self._worker = ExitStack()
        self._recorder: WebcamRecorder | None = None
        self.preview: WebPreview | None = None

    @property
    def is_recording(self) -> bool:
        return self._recorder is not None

    def _start_pipeline(self, recorder: WebcamRecorder | None = None) -> None:
        """Open one camera stream. Only a recording pipeline needs to drain writes on exit."""
        preview = WebPreview()
        self._worker.enter_context(start_frame_pipeline_in_thread(
            preview, live_sensor_frames(), self._builder, self._model,
            write_sensor_frame=recorder.write_sensor_frame if recorder else None,
            recording_interval_s=self._recording_interval_s,
            drain_on_close=recorder is not None,
        ))
        self.preview = preview
        self._recorder = recorder

    def start_preview(self) -> None:
        if self.preview is None:
            self._start_pipeline()

    def stop_preview(self) -> None:
        if self.is_recording:
            raise ValueError("Stop recording before leaving Live sensors")
        self.close()

    def start_recording(self) -> None:
        if self.is_recording:
            raise ValueError("A recording is already active")
        if self.preview is None or self.preview.snapshot().ended:
            raise ValueError("Start the live camera before recording")

        # Reserve the folder before interrupting preview, then release the camera before reopening it.
        recorder = WebcamRecorder(self._recordings_root)
        self.close()
        self._start_pipeline(recorder)

    def stop_recording(self) -> str:
        """Drain queued frames before publishing the run, then return to live preview."""
        recorder, preview = self._recorder, self.preview
        if recorder is None or preview is None:
            raise ValueError("No recording is active")
        self.close()
        try:
            error = preview.snapshot().error
            if error:
                raise OSError(f"Recording failed: {error}")
            recorder.finish()
            return recorder.output.name
        finally:
            self.start_preview()

    def close(self) -> None:
        """Join the worker and release the camera. Only an explicit recording stop publishes a run."""
        self._worker.close()
        self.preview = None
        self._recorder = None
