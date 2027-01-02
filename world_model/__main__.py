"""Start the website from an IDE or with python -m world_model."""

from __future__ import annotations

import logging
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

# Editors can run this file directly without supplying a package context.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from world_model import config
from world_model.models import ModelInference
from world_model.models.model_selection import ModelSelection
from world_model.pipeline.frame_pipeline import start_frame_pipeline_in_thread
from world_model.recording.webcam_recorder import WebcamRecorder
from world_model.sensors.live_sensor_frame_stream import live_sensor_frames
from world_model.sensors.recorded_scene_reader import RecordedSceneReader
from world_model.viewer.frame_requests import FrameRequests
from world_model.viewer.web_viewer import WebViewer
from world_model.viewer.web_preview import WebPreview
from world_model.world.builder import WorldBuilder


def run_web_viewer(builder: WorldBuilder, model: ModelInference | None) -> None:
    """Set up recorded scene requests and start live capture only on demand."""
    reader = RecordedSceneReader(config.RECORDINGS_ROOT, config.NUSCENES_ROOT, config.NUSCENES_VERSION)
    requests = FrameRequests()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-loader") as loader, ExitStack() as live_worker:
        selection = ModelSelection(loader, config.WEIGHTS_ROOT, model)
        active_feed: WebPreview | None = None
        recorder: WebcamRecorder | None = None

        def live_feed() -> WebPreview | None:
            return active_feed

        def stop_live_feed() -> None:
            nonlocal active_feed
            if recorder is not None:
                raise ValueError("Stop recording before leaving Live sensors")
            if active_feed is not None:
                live_worker.close()
                active_feed = None

        def start_live_feed() -> None:
            nonlocal active_feed
            if active_feed is not None:
                return
            feed = WebPreview()
            live_worker.enter_context(start_frame_pipeline_in_thread(feed, live_sensor_frames(), builder, selection))
            active_feed = feed

        def start_recording() -> None:
            nonlocal active_feed, recorder
            if recorder is not None:
                raise ValueError("A recording is already active")
            if active_feed is None or active_feed.snapshot().ended:
                raise ValueError("Start the live camera before recording")
            new_recorder = WebcamRecorder(config.RECORDINGS_ROOT)
            live_worker.close()
            feed = WebPreview()
            live_worker.enter_context(start_frame_pipeline_in_thread(
                feed, live_sensor_frames(), builder, selection, new_recorder.write_sensor_frame,
                recording_interval_s=config.RECORDING_INTERVAL_S, drain_on_close=True,
            ))
            active_feed = feed
            recorder = new_recorder

        def stop_recording() -> str:
            nonlocal active_feed, recorder
            if recorder is None or active_feed is None:
                raise ValueError("No recording is active")
            live_worker.close()
            error = active_feed.snapshot().error
            try:
                if error:
                    raise OSError(f"Recording failed: {error}")
                recorder.finish()
                return recorder.output.name
            finally:
                recorder = None
                active_feed = None
                start_live_feed()

        viewer = WebViewer(requests=requests, reader=reader, scene=config.NUSCENES_SCENE,
                           start_frame=config.START_FRAME,
                           port=config.WEB_PORT, max_range_m=builder.max_range_m, fps=config.FPS,
                           live_feed=live_feed,
                           start_live_feed=start_live_feed, stop_live_feed=stop_live_feed,
                           start_recording=start_recording, stop_recording=stop_recording,
                           is_recording=lambda: recorder is not None, model_selection=selection)
        with start_frame_pipeline_in_thread(viewer, requests.sensor_frames(), builder, selection):
            viewer.run()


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
    run_web_viewer(builder, model)


if __name__ == "__main__":
    main()
