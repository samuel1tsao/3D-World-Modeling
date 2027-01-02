"""Browser viewer for replay and live sensor previews."""

import base64
import json
import os
import shutil
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryFile
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import numpy as np

from world_model import Box3D, Scene
from world_model.adapters import SensorFrame
from world_model.models.model_selection import ModelSelection
from world_model.recording.archive import write_recording_zip
from world_model.recording.recorder import delete_completed_recording
from world_model.sensors.recorded_scene_reader import RecordedScene, RecordedSceneReader
from .frame_requests import FrameRequests
from .web_preview import WebPreview


def box_edges_xy(boxes: tuple[Box3D, ...]) -> list:
    """Project each rig-frame box onto the top view."""
    return [[box.corners_m[[a, b], :2].tolist() for a, b in box.EDGES] for box in boxes]


def make_handler(preview: WebPreview, requests: FrameRequests, reader: RecordedSceneReader,
                 scene: str, start_frame: int, *, max_range_m: float | None, fps: float,
                 live_feed: Callable[[], WebPreview | None] | None,
                 start_live_feed: Callable[[], None] | None, stop_live_feed: Callable[[], None] | None,
                 start_recording: Callable[[], None] | None = None, stop_recording: Callable[[], str] | None = None,
                 is_recording: Callable[[], bool] | None = None,
                 model_selection: ModelSelection | None = None):
    """Live clients sample the latest result. Replay requests a specific frame."""
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("FPS must be positive and finite")
    # Watchfiles supplies this variable even on the first launch.
    reload_id = uuid4().hex if "WATCHFILES_CHANGES" in os.environ else None

    class ViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def respond(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def json_response(self, status: int, value: dict) -> None:
            self.respond(status, json.dumps(value).encode("utf-8"), "application/json")

        def selected_scene(self, mode: str, query: dict) -> RecordedScene | None:
            if mode == "replay":
                return reader.open_recording(query.get("recording", [None])[0])
            return reader.open_nuscenes_scene(query.get("scene", [scene])[0])

        def host_allowed(self) -> bool:
            # SSH forwarding can use a different port on the browser's machine.
            host, separator, port = self.headers.get("Host", "").lower().partition(":")
            return host in ("127.0.0.1", "localhost") and (
                not separator or (port.isascii() and port.isdecimal() and len(port) <= 5 and 1 <= int(port) <= 65535)
            )

        def local_action_allowed(self) -> bool:
            origin = self.headers.get("Origin")
            return self.host_allowed() and (not origin or origin == f"http://{self.headers['Host']}")

        def change_live_feed(self, request, change: Callable[[], None] | None) -> None:
            source = parse_qs(request.query).get("source", [None])[0]
            if not self.local_action_allowed():
                self.json_response(403, {"error": "Live capture controls require the local viewer"})
            elif change is None or source != "live":
                self.json_response(404, {"error": "Live source is unavailable"})
            else:
                try:
                    change()
                except ValueError as error:
                    self.json_response(409, {"error": str(error)})
                else:
                    self.json_response(200, {"source": source})

        def change_recording(self, start: bool) -> None:
            if not self.local_action_allowed():
                self.json_response(403, {"error": "Recording controls require the local viewer"})
            elif start_recording is None or stop_recording is None:
                self.json_response(404, {"error": "Live recording is unavailable"})
            else:
                try:
                    if start:
                        start_recording()
                        result = {"recording_active": True}
                    else:
                        result = {"recording_active": False, "saved_recording": stop_recording()}
                except ValueError as error:
                    self.json_response(409, {"error": str(error)})
                except (OSError, RuntimeError) as error:
                    self.json_response(500, {"error": str(error)})
                else:
                    self.json_response(200, result)

        def change_model(self, request) -> None:
            if not self.local_action_allowed():
                self.json_response(403, {"error": "Model selection requires the local viewer"})
                return
            if model_selection is None:
                self.json_response(404, {"error": "Model selection is unavailable"})
                return
            name = parse_qs(request.query).get("name", [""])[0]
            if name not in model_selection.options:
                self.json_response(400, {"error": "Unknown model"})
                return
            try:
                model_selection.request(name)
            except RuntimeError as error:
                self.json_response(409, {"error": str(error)})
            else:
                self.json_response(200, model_selection.status())

        def do_POST(self) -> None:
            request = urlsplit(self.path)
            if request.path == "/api/live":
                self.change_live_feed(request, start_live_feed)
            elif request.path == "/api/live-recording":
                self.change_recording(start=True)
            elif request.path == "/api/model":
                self.change_model(request)
            else:
                self.json_response(404, {"error": "Unknown request"})

        def do_DELETE(self) -> None:
            request = urlsplit(self.path)
            if request.path == "/api/live":
                self.change_live_feed(request, stop_live_feed)
                return
            if request.path == "/api/live-recording":
                self.change_recording(start=False)
                return
            if not self.local_action_allowed():
                self.json_response(403, {"error": "Recording deletion requires the local viewer"})
                return
            name = parse_qs(request.query).get("recording", [""])[0]
            if request.path != "/api/recording":
                self.json_response(404, {"error": "Recording is unavailable"})
            elif not name or self.headers.get("X-Confirm-Delete") != name:
                self.json_response(400, {"error": "Confirm the recording name before deleting"})
            else:
                try:
                    delete_completed_recording(reader.recordings_root, name)
                except FileNotFoundError:
                    self.json_response(404, {"error": "Recording is unavailable"})
                except OSError:
                    self.json_response(500, {"error": "Could not fully remove the recording. Refresh the list."})
                else:
                    reader.forget_recording()
                    self.json_response(200, {"deleted": name})

        def do_GET(self) -> None:
            if not self.host_allowed():
                self.send_error(403)
                return
            request = urlsplit(self.path)
            query = parse_qs(request.query)
            name = query.get("recording", [None])[0]
            selected_mode = query.get("source", ["replay"])[0]
            if selected_mode not in ("nuscenes", "replay", "live"):
                self.json_response(400, {"error": "Unknown source"})
                return
            live = selected_mode == "live"
            if request.path == "/":
                page = Path(__file__).with_name("web_viewer.html").read_bytes()
                self.respond(200, page, "text/html; charset=utf-8")
            elif request.path == "/api/model" and model_selection is not None:
                self.json_response(200, model_selection.status())
            elif request.path == "/api/viewer" or (not live and request.path == "/api/replay"):
                try:
                    source = self.selected_scene(selected_mode, query) if not live else None
                    recordings = reader.recording_names()
                    recording = source.recording_name if source else None
                    managed = recording in recordings
                    use_start = selected_mode == "replay" and not name
                    info = dict(live=live, source=selected_mode, scene=selected_mode if live else scene,
                                count=0, start=0, fps=fps, recordings=recordings,
                                recording_controls=live and start_recording is not None,
                                recording_active=bool(live and is_recording and is_recording()),
                                download_recording=recording is not None, delete_recording=managed,
                                recording=recording if managed else None,
                                reload_id=reload_id)
                    if source is not None:
                        first_us, last_us = source.time_bounds_us()
                        info.update(scene=source.name, count=source.total_frames, duration_us=last_us - first_us)
                        if use_start and 0 <= start_frame < source.total_frames:
                            info["start"] = start_frame
                    if selected_mode == "nuscenes":
                        info["scenes"] = source.scene_names()
                except (OSError, ValueError, KeyError) as error:
                    self.json_response(404, {"error": str(error)})
                else:
                    self.json_response(200, info)
            elif request.path == "/api/reload" and reload_id is not None:
                self.json_response(200, {"id": reload_id})
            elif request.path == "/recording.zip" and selected_mode == "replay":
                try:
                    source = reader.open_recording(name)
                except (OSError, ValueError, KeyError) as error:
                    self.json_response(404, {"error": str(error)})
                else:
                    if source is None:
                        self.json_response(404, {"error": "Recording is unavailable"})
                    else:
                        self.send_recording(source.dataset)
            elif request.path == "/api/latest" and live:
                feed = live_feed() if live_feed else preview
                if feed is None:
                    self.json_response(200, dict(sequence=0, age=None, ended=True, error=None))
                    return
                snapshot = feed.snapshot()
                age = None if snapshot.received is None else time.monotonic() - snapshot.received
                status = dict(sequence=snapshot.sequence, age=age, ended=snapshot.ended, error=snapshot.error)
                status["recording_active"] = bool(is_recording and is_recording())
                since = query.get("since", [""])[0]
                if snapshot.latest is None or since == str(snapshot.sequence):
                    self.json_response(200, status)
                else:
                    self.send_frame(*snapshot.latest, snapshot.processing_ms, status)
            elif request.path == "/api/frame" and not live:
                try:
                    source = self.selected_scene(selected_mode, query)
                    if source is None:
                        raise FileNotFoundError("No saved recordings")
                    first_us, _ = source.time_bounds_us()
                except (OSError, ValueError, KeyError) as error:
                    self.json_response(404, {"error": str(error)})
                    return
                try:
                    index = int(query["index"][0])
                    if not 0 <= index < source.total_frames:
                        raise ValueError("Frame index out of range")
                except (KeyError, ValueError, IndexError):
                    self.json_response(400, {"error": "Invalid frame index"})
                    return
                try:
                    previous = preview.snapshot().sequence
                    request_id = requests.request_frame(source, index, report_error=preview.fail_request)
                    snapshot = preview.wait_for_frame(request_id, previous)
                    display_scene, frame = snapshot.latest
                    self.send_frame(display_scene, frame, snapshot.processing_ms, {
                        "index": index, "elapsed_us": frame.reference_timestamp_us - first_us,
                    })
                except (OSError, ValueError, KeyError) as error:
                    self.json_response(500, {"error": str(error)})
            else:
                self.send_error(404)

        def send_recording(self, dataset) -> None:
            # Build a complete archive on disk before sending headers or any bytes.
            try:
                archive = TemporaryFile()
            except OSError:
                self.send_error(500, "Could not create temporary recording archive")
                return
            with archive:
                try:
                    write_recording_zip(dataset, archive)
                    size = archive.tell()
                    archive.seek(0)
                except (OSError, ValueError) as error:
                    self.send_error(500, "Could not package recording", str(error))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", 'attachment; filename="recording.zip"')
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    shutil.copyfileobj(archive, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The browser cancelled the download.

        def send_frame(self, display_scene: Scene, frame: SensorFrame, processing_ms: float, metadata: dict) -> None:
            # Sensor layers precede any model point clouds in WorldBuilder.
            lidar, radar = display_scene.points[:2]
            grid = display_scene.occupancy_grid
            ground_truth = display_scene.ground_truth_boxes
            occupied = []
            if grid is not None:
                occupied = ((np.argwhere(grid.occupied) + .5) * grid.resolution_m - grid.range_m).tolist()
            self.json_response(200, {
                **metadata, "frame_id": display_scene.frame_id,
                "timestamps": frame.capture_timestamps_us,
                "image_mime": f"image/{frame.camera_image.encoding}",
                "image": base64.b64encode(frame.camera_image.data).decode("ascii"),
                "lidar": lidar.xyz_m[:, :2].tolist(), "radar": radar.xyz_m[:, :2].tolist(),
                "processing_ms": processing_ms, "occupied": occupied,
                "cell_size": grid.resolution_m if grid is not None else None,
                "boxes": box_edges_xy(display_scene.boxes),
                "ground_truth_boxes": box_edges_xy(ground_truth) if ground_truth is not None else None,
                "range": max_range_m,
            })

    return ViewerHandler


class WebViewer:
    """Serve a recording or the latest completed sensor preview."""

    def __init__(self, requests: FrameRequests, reader: RecordedSceneReader, scene: str, start_frame: int = 0, *,
                 port: int, max_range_m: float | None, fps: float,
                 live_feed: Callable[[], WebPreview | None] | None = None,
                 start_live_feed: Callable[[], None] | None = None,
                 stop_live_feed: Callable[[], None] | None = None,
                 start_recording: Callable[[], None] | None = None,
                 stop_recording: Callable[[], str] | None = None,
                 is_recording: Callable[[], bool] | None = None,
                 model_selection: ModelSelection | None = None) -> None:
        self.requests = requests
        self.reader = reader
        self.preview = WebPreview()
        self.scene = scene
        self.start_frame = start_frame
        self.port = port
        self.max_range_m = max_range_m
        self.fps = fps
        self.live_feed = live_feed
        self.start_live_feed = start_live_feed
        self.stop_live_feed = stop_live_feed
        self.start_recording = start_recording
        self.stop_recording = stop_recording
        self.is_recording = is_recording
        self.model_selection = model_selection

    def receive_scene(self, scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        request_id = self.requests.request_id_for(frame)
        if request_id is None:
            return  # A later replay request already loaded its frame.
        self.preview.update(scene, frame, processing_ms, request_id)

    def finish(self, error: Exception | None = None) -> None:
        self.preview.finish(error)

    def run(self) -> None:
        """Serve browser requests on the calling thread until interrupted."""
        handler = make_handler(self.preview, self.requests, self.reader, self.scene, self.start_frame,
                               max_range_m=self.max_range_m, fps=self.fps,
                               live_feed=self.live_feed,
                               start_live_feed=self.start_live_feed, stop_live_feed=self.stop_live_feed,
                               start_recording=self.start_recording, stop_recording=self.stop_recording,
                               is_recording=self.is_recording, model_selection=self.model_selection)
        with HTTPServer(("127.0.0.1", self.port), handler) as server:
            print(f"Browser viewer at http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                self.requests.close()
