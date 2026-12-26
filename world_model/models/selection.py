"""Load the web viewer's selected model while workers keep processing frames."""

from collections.abc import Callable
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from threading import Lock
from time import monotonic

from .interface import ModelInference, SharedInference


@dataclass(frozen=True)
class ActiveModel:
    name: str
    inference: ModelInference | None
    activated_at: float


class ModelSelection:
    """The HTTP thread selects a model. Capture workers snapshot it per frame."""

    def __init__(self, options: dict[str, str], load: Callable[[str], ModelInference | None],
                 executor: Executor, initial_name: str, initial_model: ModelInference | None) -> None:
        self.options = options
        self._load = load
        self._executor = executor
        self._lock = Lock()
        inference = SharedInference(initial_model) if initial_model is not None else None
        self._active = ActiveModel(initial_name, inference, monotonic())
        self._loading: tuple[str, Future[ModelInference | None]] | None = None
        self._error: str | None = None

    def active(self) -> ActiveModel:
        with self._lock:
            return self._active

    def request(self, name: str) -> None:
        if self._loading is not None:
            raise RuntimeError("A model is already loading")
        self._error = None
        if name != self._active.name or (name == "none" and self._active.inference is not None):
            self._loading = name, self._executor.submit(self._load, name)

    def status(self) -> dict:
        """The HTTP thread publishes the loaded model when a status request observes completion."""
        if self._loading is not None:
            name, future = self._loading
            if future.done():
                self._loading = None
                try:
                    inference = future.result()
                except (Exception, SystemExit) as error:
                    self._error = str(error) or type(error).__name__
                else:
                    with self._lock:
                        shared = SharedInference(inference) if inference is not None else None
                        self._active = ActiveModel(name, shared, monotonic())
        return {
            "options": self.options,
            "active": self._active.name,
            "loading": self._loading[0] if self._loading else None,
            "error": self._error,
        }

    def deliver_if_active(self, model: ActiveModel, deliver: Callable[[], None]) -> bool:
        # Keep publication ordered with activation, even if inference was already in flight.
        with self._lock:
            if model is not self._active:
                return False
            deliver()
            return True
