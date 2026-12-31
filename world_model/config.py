"""Application defaults. Machine-specific paths and the port can be set before launch."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_PORT = int(os.getenv("WORLD_MODEL_PORT", "8765"))
NUSCENES_ROOT = Path(os.getenv("WORLD_MODEL_NUSCENES_ROOT", PROJECT_ROOT / "data" / "nuscenes"))
NUSCENES_VERSION = os.getenv("WORLD_MODEL_NUSCENES_VERSION", "v1.0-mini")
RECORDINGS_ROOT = Path(os.getenv("WORLD_MODEL_RECORDINGS_ROOT", PROJECT_ROOT / "recorder"))
WEIGHTS_ROOT = Path(os.getenv("WORLD_MODEL_WEIGHTS_ROOT", PROJECT_ROOT / "data" / "weights"))

# World building and display
GRID_RANGE_M = 50.0
CELL_SIZE_M = 0.25
MAX_RANGE_M = 45.0  # Set to None to disable cropping.
LIDAR_STRIDE = 4
FPS = 2.0

# Website startup. The browser can change source, scene, frame and model.
WEB_SOURCE = "replay"  # Saved recordings, including an empty library.
NUSCENES_SCENE = "scene-0061"
START_FRAME = 0
RECORDER_CAPACITY = 100

# Existing offline IDE workflows. Website controls do not use these capture limits.
STARTUP = "web"  # web, matplotlib, synthetic, capture_nuscenes or capture_live
CAPTURE_COUNT: int | None = None
RECORD_LIVE = False  # Requires a finite CAPTURE_COUNT.
