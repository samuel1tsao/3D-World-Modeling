"""Start the website from an IDE or with python -m world_model."""

from __future__ import annotations

import logging
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from world_model import config
from world_model.live_capture_session import LiveCaptureSession
from world_model.models import ActiveModel, ModelInference
from world_model.pipeline.frame_pipeline import start_frame_pipeline_in_thread
from world_model.sensors.recorded_scene_reader import RecordedSceneReader
from world_model.user_interface.frame_requests import FrameRequests
from world_model.user_interface.web_server import serve_website
from world_model.user_interface.website_controls import WebsiteControls
from world_model.world.world_builder import WorldBuilder


def run_website(builder: WorldBuilder, model: ModelInference | None) -> None:
    """Set up recorded scene requests and start live capture only on demand."""
    reader = RecordedSceneReader(config.RECORDINGS_ROOT, config.NUSCENES_ROOT, config.NUSCENES_VERSION)
    requests = FrameRequests()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-loader") as loader:
        active_model = ActiveModel(loader, config.WEIGHTS_ROOT, model)
        live_session = LiveCaptureSession(
            builder, active_model, recordings_root=config.RECORDINGS_ROOT,
            recording_interval_s=config.RECORDING_INTERVAL_S,
        )
        controls = WebsiteControls(
            requests=requests, reader=reader, default_scene=config.NUSCENES_SCENE, start_frame=config.START_FRAME,
            max_range_m=builder.max_range_m, fps=config.FPS,
            live_session=live_session, active_model=active_model,
        )
        with (
            closing(live_session),
            start_frame_pipeline_in_thread(controls, requests.sensor_frames(), builder, active_model),
        ):
            serve_website(controls, port=config.WEB_PORT)


def main(*, model: ModelInference | None = None) -> None:
    """Start the configured application. Sensor and model selection happen in the browser."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("nuScenes %s (%s) | Recordings %s | Weights %s",
                 config.NUSCENES_ROOT, config.NUSCENES_VERSION,
                 config.RECORDINGS_ROOT, config.WEIGHTS_ROOT)
    if config.LIDAR_STRIDE < 1 or config.FPS <= 0:
        raise ValueError("LIDAR_STRIDE and FPS must be positive")
    if not math.isfinite(config.RECORDING_INTERVAL_S) or config.RECORDING_INTERVAL_S < 0:
        raise ValueError("RECORDING_INTERVAL_S must be finite and nonnegative")
    if not 0 <= config.WEB_PORT <= 65535:
        raise ValueError("WEB_PORT (WORLD_MODEL_PORT) must be between 0 and 65535")
    builder = WorldBuilder(
        grid_range_m=config.GRID_RANGE_M, cell_size_m=config.CELL_SIZE_M,
        max_range_m=config.MAX_RANGE_M, lidar_stride=config.LIDAR_STRIDE,
    )
    run_website(builder, model)


if __name__ == "__main__":
    main()
