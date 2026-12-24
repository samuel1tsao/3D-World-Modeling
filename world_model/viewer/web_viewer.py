"""Browser viewer for replay and live sensor previews."""

import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from world_model import Box3D, Scene
from world_model.adapters import SensorFrame
from .playback import ViewerPlayback
from .web_preview import WebPreview


def box_edges_xy(boxes: tuple[Box3D, ...]) -> list:
    """Project each rig-frame box onto the top view."""
    return [[box.corners_m[[a, b], :2].tolist() for a, b in box.EDGES] for box in boxes]


def make_handler(preview: WebPreview, playback: ViewerPlayback | None, scene: str, start_frame: int, *,
                 max_range_m: float | None, fps: float):
    """Live clients sample the latest result. Replay requests a specific frame."""
    live = playback is None
    total_frames = playback.total_frames if playback else None
    if playback and not 0 <= start_frame < playback.total_frames:
        raise ValueError(f"Invalid start frame {start_frame} for {total_frames} frames")
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("FPS must be positive and finite")
    viewer_info = dict(live=live, scene=scene, count=total_frames, start=start_frame, fps=fps)
    if playback is not None:
        first_us, last_us = playback.time_bounds_us()
        viewer_info["duration_us"] = last_us - first_us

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

        def do_GET(self) -> None:
            allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host") not in allowed_hosts:
                self.send_error(403)
                return
            request = urlsplit(self.path)
            if request.path == "/":
                page = Path(__file__).with_name("web_viewer.html").read_bytes()
                self.respond(200, page, "text/html; charset=utf-8")
            elif request.path == "/api/viewer" or (not live and request.path == "/api/replay"):
                self.json_response(200, viewer_info)
            elif request.path == "/api/latest" and live:
                snapshot = preview.snapshot()
                age = None if snapshot.received is None else time.monotonic() - snapshot.received
                status = dict(sequence=snapshot.sequence, age=age, ended=snapshot.ended, error=snapshot.error)
                since = parse_qs(request.query).get("since", [""])[0]
                if snapshot.latest is None or since == str(snapshot.sequence):
                    self.json_response(200, status)
                else:
                    self.send_frame(*snapshot.latest, snapshot.processing_ms, status)
            elif request.path == "/api/frame" and playback is not None:
                try:
                    index = int(parse_qs(request.query)["index"][0])
                    if not 0 <= index < playback.total_frames:
                        raise ValueError("Frame index out of range")
                except (KeyError, ValueError, IndexError):
                    self.json_response(400, {"error": "Invalid frame index"})
                    return
                try:
                    previous = preview.snapshot().sequence
                    playback.request_frame(index)
                    snapshot = preview.wait_for_frame(index, previous)
                    display_scene, frame = snapshot.latest
                    self.send_frame(display_scene, frame, snapshot.processing_ms, {
                        "index": index, "elapsed_us": frame.reference_timestamp_us - first_us,
                    })
                except (OSError, ValueError, KeyError) as error:
                    self.json_response(500, {"error": str(error)})
            else:
                self.send_error(404)

        def send_frame(self, display_scene: Scene, frame: SensorFrame, processing_ms: float, metadata: dict) -> None:
            image = Image.fromarray(frame.image_rgb)
            image.thumbnail((960, 540))
            data = io.BytesIO()
            image.save(data, format="JPEG", quality=85)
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
                "image": base64.b64encode(data.getvalue()).decode("ascii"),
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

    def __init__(self, playback: ViewerPlayback | None, scene: str, start_frame: int = 0, *,
                 port: int, max_range_m: float | None, fps: float) -> None:
        self.playback = playback
        self.preview = WebPreview()
        self.scene = scene
        self.start_frame = start_frame
        self.port = port
        self.max_range_m = max_range_m
        self.fps = fps

    def receive_scene(self, scene: Scene, frame: SensorFrame, processing_ms: float) -> None:
        index = self.playback.frame_indices[scene.frame_id] if self.playback else None
        self.preview.update(scene, frame, processing_ms, index)

    def finish(self, error: Exception | None = None) -> None:
        self.preview.finish(str(error) if error is not None else None)

    def run(self) -> None:
        """Serve the configured source on the calling thread until interrupted."""
        handler = make_handler(self.preview, self.playback, self.scene, self.start_frame,
                               max_range_m=self.max_range_m, fps=self.fps)
        with HTTPServer(("127.0.0.1", self.port), handler) as server:
            print(f"Browser viewer at http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                if self.playback:
                    self.playback.close()
