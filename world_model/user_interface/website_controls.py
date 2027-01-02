"""Coordinate website selections with recorded frames and live capture."""
import time
from dataclasses import dataclass, field

from world_model import Scene
from world_model.adapters import SensorFrame
from world_model.live_capture_session import LiveCaptureSession
from world_model.models import ActiveModel
from world_model.recording.recording_library import delete_completed_recording
from world_model.sensors.recorded_scene_reader import RecordedScene, RecordedSceneReader
from .frame_requests import FrameRequests
from .frame_response import frame_response
from .web_preview import WebPreview


@dataclass
class WebsiteControls:
    """The server requests frames here. The recorded pipeline returns completed scenes here."""

    requests: FrameRequests
    reader: RecordedSceneReader
    default_scene: str
    start_frame: int
    max_range_m: float | None
    fps: float
    live_session: LiveCaptureSession
    active_model: ActiveModel
    preview: WebPreview = field(default_factory=WebPreview, init=False)

    def receive_scene(self, scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        request_id = self.requests.request_id_for(frame)
        if request_id is None:
            return  # A later replay request already loaded its frame.
        self.preview.update(scene, frame, processing_ms, request_id)

    def finish(self, error: Exception | None = None) -> None:
        self.preview.finish(error)

    def selected_scene(self, source: str, recording: str | None, scene: str | None) -> RecordedScene | None:
        if source == "replay":
            return self.reader.open_recording(recording)
        if source == "nuscenes":
            return self.reader.open_nuscenes_scene(scene or self.default_scene)
        return None

    def source_info(self, source: str, recording: str | None, scene: str | None) -> dict:
        selected = self.selected_scene(source, recording, scene)
        recordings = self.reader.recording_names()
        name = selected.recording_name if selected else None
        live = source == "live"
        info = dict(
            live=live, source=source, scene="live" if live else self.default_scene,
            count=0, start=0, fps=self.fps, recordings=recordings,
            recording_controls=live, recording_active=live and self.live_session.is_recording,
            download_recording=name is not None, delete_recording=name in recordings,
            recording=name if name in recordings else None,
        )
        if selected is not None:
            first_us, last_us = selected.time_bounds_us()
            info.update(scene=selected.name, count=selected.total_frames, duration_us=last_us - first_us)
            if source == "replay" and not recording and 0 <= self.start_frame < selected.total_frames:
                info["start"] = self.start_frame
            if source == "nuscenes":
                info["scenes"] = selected.scene_names()
        return info

    def recorded_frame(self, scene: RecordedScene, index: int) -> dict:
        """Wait on the HTTP thread for the pipeline result matching this exact request."""
        first_us, _ = scene.time_bounds_us()
        previous = self.preview.snapshot().sequence
        request_id = self.requests.request_frame(scene, index, report_error=self.preview.fail_request)
        snapshot = self.preview.wait_for_frame(request_id, previous)
        display_scene, frame = snapshot.latest
        result = frame_response(display_scene, frame, snapshot.processing_ms, self.max_range_m)
        result.update(index=index, elapsed_us=frame.reference_timestamp_us - first_us)
        return result

    def latest_live_frame(self, since: str) -> dict:
        """Poll without opening the camera or resending an unchanged image."""
        feed = self.live_session.preview
        if feed is None:
            return dict(sequence=0, age=None, ended=True, error=None)
        snapshot = feed.snapshot()
        age = None if snapshot.received is None else time.monotonic() - snapshot.received
        status = dict(sequence=snapshot.sequence, age=age, ended=snapshot.ended, error=snapshot.error,
                      recording_active=self.live_session.is_recording)
        if snapshot.latest is not None and since != str(snapshot.sequence):
            status.update(frame_response(*snapshot.latest, snapshot.processing_ms, self.max_range_m))
        return status

    def delete_recording(self, name: str) -> None:
        delete_completed_recording(self.reader.recordings_root, name)
        self.reader.forget_recording()
