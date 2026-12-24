"""Browser viewer for a recorded nuScenes scene."""

import base64
import io
import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from world_model import Scene
from world_model.adapters import SensorFrame

SceneReader = Callable[[int], tuple[Scene, SensorFrame]]


def make_handler(read_scene: SceneReader, scene: str, total_frames: int, start_frame: int, *,
                 max_range_m: float | None, fps: float):
    """Serve the application's display geometry and matching camera preview."""
    if not 0 <= start_frame < total_frames:
        raise ValueError(f"Frame {start_frame} is outside 0..{total_frames - 1}")
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("FPS must be positive and finite")

    class ReplayHandler(BaseHTTPRequestHandler):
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

        def do_GET(self) -> None:
            allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host") not in allowed_hosts:
                self.send_error(403)
                return
            request = urlsplit(self.path)
            if request.path == "/":
                page = Path(__file__).with_name("web_viewer.html").read_bytes()
                self.respond(200, page, "text/html; charset=utf-8")
            elif request.path == "/api/replay":
                self.json_response(200, dict(scene=scene, count=total_frames, start=start_frame, fps=fps))
            elif request.path == "/api/frame":
                try:
                    index = int(parse_qs(request.query)["index"][0])
                    if not 0 <= index < total_frames:
                        raise ValueError("Frame index out of range")
                except (KeyError, ValueError, IndexError):
                    self.json_response(400, {"error": "Invalid frame index"})
                    return
                try:
                    display_scene, frame = read_scene(index)
                    image = Image.fromarray(frame.image_rgb)
                    image.thumbnail((960, 540))
                    data = io.BytesIO()
                    image.save(data, format="JPEG", quality=85)
                    points = {cloud.sensor: cloud.xyz_m[:, :2].tolist() for cloud in display_scene.points}
                    self.json_response(200, {
                        "index": index, "frame_id": display_scene.frame_id,
                        "timestamps": frame.capture_timestamps_us,
                        "image": base64.b64encode(data.getvalue()).decode("ascii"),
                        "lidar": points["lidar"], "radar": points["radar"],
                        "range": max_range_m,
                    })
                except (OSError, ValueError, KeyError) as error:
                    self.json_response(500, {"error": str(error)})
            else:
                self.send_error(404)

    return ReplayHandler


class WebViewer:
    """Display a recorded scene in a browser. Live sources are not yet supported."""

    def __init__(self, read_scene: SceneReader, scene: str, total_frames: int, start_frame: int, *,
                 port: int, max_range_m: float | None, fps: float) -> None:
        self.read_scene = read_scene
        self.scene = scene
        self.total_frames = total_frames
        self.start_frame = start_frame
        self.port = port
        self.max_range_m = max_range_m
        self.fps = fps

    def run(self) -> None:
        """Serve the configured recording on the calling thread until interrupted."""
        handler = make_handler(self.read_scene, self.scene, self.total_frames, self.start_frame,
                               max_range_m=self.max_range_m, fps=self.fps)
        with HTTPServer(("127.0.0.1", self.port), handler) as server:
            print(f"Browser viewer at http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
