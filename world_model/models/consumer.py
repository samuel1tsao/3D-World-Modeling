"""One worker call per accepted frame keeps inference and sensor geometry together."""
import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass

from world_model import Scene
from world_model.adapters import SensorFrame
from world_model.pipeline.pubsub import Subscription
from world_model.world.builder import WorldBuilder
from .interface import ModelInference

logger = logging.getLogger(__name__)


@dataclass
class ModelConsumer:
    """Use the selected model and world builder for each frame on this subscription."""

    model: ModelInference | None
    builder: WorldBuilder

    async def run(self, subscription: Subscription, handle_scene: Callable[[Scene], None]) -> None:
        async for frame in subscription:
            scene = await asyncio.to_thread(self.process_frame, frame)
            handle_scene(scene)

    def process_frame(self, frame: SensorFrame) -> Scene:
        predictions = None
        if self.model is not None:
            try:
                predictions = self.model.predict(frame)
                if predictions is not None and predictions.frame_id != frame.frame_id:
                    raise ValueError("Prediction belongs to a different frame")
            except Exception:
                # Keep recording and sensor playback usable after a bad prediction.
                logger.exception("Prediction failed for frame %s", frame.frame_id)
                predictions = None
        return self.builder.build(frame, predictions)
