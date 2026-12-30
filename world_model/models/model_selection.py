"""Switch the model shared by live and stored frame processing."""

from concurrent.futures import Executor
from pathlib import Path
from threading import Lock

from world_model import Scene
from world_model.adapters import SensorFrame

from .interface import ModelInference, SharedInference
from .yolo_depth import YoloLidar, load_yolo_depth, load_yolo_metric_depth


def load_web_model(name: str, weights: Path) -> ModelInference:
    """Load the selected weights without changing the existing command-line presets."""
    if name == "yolo_lidar":
        return load_yolo_depth(weights)
    if name == "yolo_depth_baseline":
        return load_yolo_metric_depth(weights / "yolo11n.pt")
    if name == "yolo_depth_finetuned":
        depth = weights / "depth_anything_v2_metric_outdoor_small_nuscenes"
        if not depth.is_dir():
            raise FileNotFoundError(f"Missing fine-tuned depth weights: {depth}")
        return load_yolo_metric_depth(weights / "yolo11n_nuscenes.pt", depth)
    raise ValueError(f"Unknown model: {name}")


class ModelSelection:
    """The HTTP handler requests changes. Both frame workers call predict on this object."""

    options = {
        "none": "None",
        "yolo_depth_baseline": "YOLO + Depth Anything (pretrained)",
        "yolo_depth_finetuned": "YOLO + Depth Anything (fine-tuned)",
        "yolo_lidar": "YOLO + LiDAR (requires LiDAR)",
    }

    def __init__(self, executor: Executor, weights: Path, initial: ModelInference | None = None):
        self._executor = executor
        self._weights = weights
        self._lock = Lock()
        self._model = SharedInference(initial) if initial is not None else None
        self._active = "none" if initial is None else "custom"
        if isinstance(initial, YoloLidar):
            self._active = "yolo_lidar"
        self._loading: str | None = None
        self._error: str | None = None

    def predict(self, frame: SensorFrame) -> Scene | None:
        # Let an in-flight frame finish with the model it started with.
        with self._lock:
            model = self._model
        return model.predict(frame) if model is not None else None

    def request(self, name: str) -> None:
        with self._lock:
            if self._loading:
                raise RuntimeError("A model is already loading")
            self._error = None
            if name == "none":
                self._model = None
                self._active = name
            elif name != self._active:
                self._loading = name
                self._executor.submit(self._load_and_activate, name)

    def _load_and_activate(self, name: str) -> None:
        # Loading weights can take seconds. Leave the previous model available throughout.
        try:
            model = SharedInference(load_web_model(name, self._weights))
        except (Exception, SystemExit) as error:  # The YOLO loader exits for missing weights.
            with self._lock:
                self._error = str(error) or type(error).__name__
                self._loading = None
        else:
            with self._lock:
                self._model = model
                self._active = name
                self._loading = None

    def status(self) -> dict:
        with self._lock:
            return dict(options=self.options, active=self._active, loading=self._loading, error=self._error)
