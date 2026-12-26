"""One worker call per accepted frame keeps inference and sensor geometry together."""
import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from world_model import Scene
from world_model.adapters import SensorFrame
from world_model.pipeline.pubsub import Subscription
from world_model.world.builder import WorldBuilder
from .interface import ModelInference
from .selection import ModelSelection

logger = logging.getLogger(__name__)


@dataclass
class ModelConsumer:
    """Use the selected model and world builder for each frame on this subscription."""

    model: ModelInference | None
    builder: WorldBuilder
    model_selection: ModelSelection | None = None

    async def run(self, subscription: Subscription, handle_scene: Callable[[Scene, SensorFrame, float], None]) -> None:
        """Deliver geometry with its exact source, even when queued frames were skipped."""
        async for frame in subscription:
            started = time.perf_counter()
            if self.model_selection is None:
                scene = await asyncio.to_thread(self.process_frame, frame)
                handle_scene(scene, frame, (time.perf_counter() - started) * 1000)
                continue

            # Retry the same frame after a switch so a waiting playback request still completes.
            while True:
                active = self.model_selection.active()
                scene = await asyncio.to_thread(self._process_frame, frame, active.inference)
                elapsed_ms = (time.perf_counter() - started) * 1000
                if self.model_selection.deliver_if_active(active, lambda: handle_scene(scene, frame, elapsed_ms)):
                    break

    def process_frame(self, frame: SensorFrame) -> Scene:
        return self._process_frame(frame, self.model)

    def _process_frame(self, frame: SensorFrame, model: ModelInference | None) -> Scene:
        predictions = None
        if model is not None:
            try:
                # Share sensor arrays while keeping reference labels out of inference.
                model_input = replace(frame, annotations=None) if frame.annotations is not None else frame
                predictions = model.predict(model_input)
                if predictions is not None and predictions.frame_id != frame.frame_id:
                    raise ValueError("Prediction belongs to a different frame")
            except Exception:
                # Keep recording and sensor playback usable after a bad prediction.
                logger.exception("Prediction failed for frame %s", frame.frame_id)
                predictions = None
        return self.builder.build(frame, predictions)
