"""Serve the local website, validate HTTP requests and return API responses."""
import json
import math
import os
import shutil
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryFile
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from world_model.recording.archive import write_recording_zip
from .website_controls import WebsiteControls


# Only these public files may be served. Never resolve a browser-supplied path on disk.
STATIC_ROOT = Path(__file__).with_name("static")
PUBLIC_FILES = {
    "/": ("index.html", "text/html"),
    "/static/styles.css": ("styles.css", "text/css"),
    "/static/controls.js": ("controls.js", "text/javascript"),
    "/static/scene_renderer.js": ("scene_renderer.js", "text/javascript"),
}


def serve_website(controls: WebsiteControls, port: int) -> None:
    """Run HTTP requests on the calling thread until shutdown."""
    if controls.fps <= 0 or not math.isfinite(controls.fps):
        raise ValueError("FPS must be positive and finite")
    reload_id = uuid4().hex if "WATCHFILES_CHANGES" in os.environ else None
    handler = partial(WebsiteRequestHandler, controls=controls, reload_id=reload_id)
    with HTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Browser viewer at http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            controls.requests.close()


class WebsiteRequestHandler(BaseHTTPRequestHandler):
    """One handler per request, sharing the controls configured at startup."""

    def __init__(self, *args, controls: WebsiteControls, reload_id: str | None):
        self.controls = controls
        self.reload_id = reload_id
        super().__init__(*args)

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

    def host_allowed(self) -> bool:
        # SSH forwarding can use a different port on the browser's machine.
        host, separator, port = self.headers.get("Host", "").lower().partition(":")
        return host in ("127.0.0.1", "localhost") and (
            not separator or (port.isascii() and port.isdecimal() and len(port) <= 5 and 1 <= int(port) <= 65535)
        )

    def local_action_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        return self.host_allowed() and (not origin or origin == f"http://{self.headers['Host']}")

    def change_live_feed(self, request, *, start: bool) -> None:
        source = parse_qs(request.query).get("source", [None])[0]
        if not self.local_action_allowed():
            self.json_response(403, {"error": "Live capture controls require the local viewer"})
        elif source != "live":
            self.json_response(404, {"error": "Live source is unavailable"})
        else:
            try:
                if start:
                    self.controls.live_session.start_preview()
                else:
                    self.controls.live_session.stop_preview()
            except ValueError as error:
                self.json_response(409, {"error": str(error)})
            else:
                self.json_response(200, {"source": source})

    def change_recording(self, start: bool) -> None:
        if not self.local_action_allowed():
            self.json_response(403, {"error": "Recording controls require the local viewer"})
        else:
            try:
                if start:
                    self.controls.live_session.start_recording()
                    result = {"recording_active": True}
                else:
                    result = {"recording_active": False, "saved_recording": self.controls.live_session.stop_recording()}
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
        name = parse_qs(request.query).get("name", [""])[0]
        try:
            self.controls.active_model.request_model_change(name)
        except ValueError as error:
            self.json_response(400, {"error": str(error)})
        except RuntimeError as error:
            self.json_response(409, {"error": str(error)})
        else:
            self.json_response(200, self.controls.active_model.status())

    def do_POST(self) -> None:
        request = urlsplit(self.path)
        if request.path == "/api/live":
            self.change_live_feed(request, start=True)
        elif request.path == "/api/live-recording":
            self.change_recording(start=True)
        elif request.path == "/api/model":
            self.change_model(request)
        else:
            self.json_response(404, {"error": "Unknown request"})

    def do_DELETE(self) -> None:
        request = urlsplit(self.path)
        if request.path == "/api/live":
            self.change_live_feed(request, start=False)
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
                self.controls.delete_recording(name)
            except FileNotFoundError:
                self.json_response(404, {"error": "Recording is unavailable"})
            except OSError:
                self.json_response(500, {"error": "Could not fully remove the recording. Refresh the list."})
            else:
                self.json_response(200, {"deleted": name})

    def do_GET(self) -> None:
        if not self.host_allowed():
            self.send_error(403)
            return
        request = urlsplit(self.path)
        query = parse_qs(request.query)
        recording = query.get("recording", [None])[0]
        scene = query.get("scene", [None])[0]
        source = query.get("source", ["replay"])[0]
        if source not in ("nuscenes", "replay", "live"):
            self.json_response(400, {"error": "Unknown source"})
            return
        live = source == "live"
        if request.path in PUBLIC_FILES:
            filename, media_type = PUBLIC_FILES[request.path]
            self.respond(200, (STATIC_ROOT / filename).read_bytes(), media_type + "; charset=utf-8")
        elif request.path == "/api/model":
            self.json_response(200, self.controls.active_model.status())
        elif request.path == "/api/viewer" or (not live and request.path == "/api/replay"):
            try:
                info = self.controls.source_info(source, recording, scene)
            except (OSError, ValueError, KeyError) as error:
                self.json_response(404, {"error": str(error)})
            else:
                self.json_response(200, {**info, "reload_id": self.reload_id})
        elif request.path == "/api/reload" and self.reload_id is not None:
            self.json_response(200, {"id": self.reload_id})
        elif request.path == "/recording.zip" and source == "replay":
            try:
                selected = self.controls.reader.open_recording(recording)
                if selected is None:
                    raise FileNotFoundError("Recording is unavailable")
            except (OSError, ValueError, KeyError) as error:
                self.json_response(404, {"error": str(error)})
            else:
                self.send_recording(selected.dataset)
        elif request.path == "/api/latest" and live:
            self.json_response(200, self.controls.latest_live_frame(query.get("since", [""])[0]))
        elif request.path == "/api/frame" and not live:
            self.send_recorded_frame(source, recording, scene, query.get("index", [""])[0])
        else:
            self.send_error(404)

    def send_recorded_frame(self, source: str, recording: str | None, scene: str | None, index: str) -> None:
        try:
            selected = self.controls.selected_scene(source, recording, scene)
            if selected is None:
                raise FileNotFoundError("No saved recordings")
        except (OSError, ValueError, KeyError) as error:
            self.json_response(404, {"error": str(error)})
            return
        try:
            position = int(index)
            if not 0 <= position < selected.total_frames:
                raise ValueError("Frame index out of range")
        except ValueError:
            self.json_response(400, {"error": "Invalid frame index"})
            return
        try:
            frame = self.controls.recorded_frame(selected, position)
        except (OSError, ValueError, KeyError) as error:
            self.json_response(500, {"error": str(error)})
        else:
            self.json_response(200, frame)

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
