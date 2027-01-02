"""Prediction contract and the active model shared by the live and recorded pipelines."""
from concurrent.futures import Executor
from pathlib import Path
from threading import Lock
from typing import Protocol

from world_model import Scene
from world_model.adapters import SensorFrame
from .model_loader import MODEL_OPTIONS, load_model
from .yolo_depth import YoloLidar


class ModelInference(Protocol):
    def predict(self, frame: SensorFrame) -> Scene | None:
        """Return only predicted geometry in rig metres with this frame ID, or None."""
        ...


class ActiveModel:
    """The website requests changes here. Both inference consumers call predict on this same object."""

    def __init__(self, loader: Executor, weights: Path, initial: ModelInference | None = None) -> None:
        self._loader = loader
        self._weights = weights
        self._state_lock = Lock()
        self._prediction_lock = Lock()
        self._model = initial
        self._name = "none" if initial is None else "custom"
        if isinstance(initial, YoloLidar):
            self._name = "yolo_lidar"
        self._loading: str | None = None
        self._error: str | None = None

    def predict(self, frame: SensorFrame) -> Scene | None:
        # Snapshot the model and its lock together. Slow predictions never hold up website controls.
        with self._state_lock:
            model, prediction_lock = self._model, self._prediction_lock
        if model is None:
            return None
        with prediction_lock:
            return model.predict(frame)

    def request_model_change(self, name: str) -> None:
        """Disable inference immediately or schedule a replacement on the loader thread."""
        if name not in MODEL_OPTIONS:
            raise ValueError("Unknown model")
        with self._state_lock:
            if self._loading:
                raise RuntimeError("A model is already loading")
            self._error = None
            if name == "none":
                self._model = None
                self._name = name
            elif name != self._name:
                self._loader.submit(self._load_and_activate, name)
                self._loading = name

    def _load_and_activate(self, name: str) -> None:
        try:
            model = load_model(name, self._weights)
        except (Exception, SystemExit) as error:
            # A failed loader must leave the current model usable.
            with self._state_lock:
                self._error = str(error) or type(error).__name__
                self._loading = None
        else:
            with self._state_lock:
                self._model = model
                self._name = name
                # Calls on the old model can finish independently of the new one.
                self._prediction_lock = Lock()
                self._loading = None

    def status(self) -> dict:
        with self._state_lock:
            return dict(options=MODEL_OPTIONS, active=self._name, loading=self._loading, error=self._error)
