"""One worker call per accepted frame keeps inference and sensor geometry together."""
import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from world_model import Scene
from world_model.adapters import SensorFrame
from world_model.pipeline.frame_bus import FrameSubscription
from world_model.world.world_builder import WorldBuilder
from .model_inference import ModelInference

logger = logging.getLogger(__name__)


@dataclass
class InferenceConsumer:
    """Build a scene for each delivered frame, with predictions when a model is selected."""

    model: ModelInference | None
    builder: WorldBuilder

    async def run(
        self, subscription: FrameSubscription, handle_scene: Callable[[Scene, SensorFrame, float], None],
    ) -> None:
        """Deliver geometry with its exact source, even when queued frames were skipped."""
        async for frame in subscription:
            started = time.perf_counter()
            scene = await asyncio.to_thread(self.process_frame, frame)
            handle_scene(scene, frame, (time.perf_counter() - started) * 1000)

    def process_frame(self, frame: SensorFrame) -> Scene:
        predictions = None
        if self.model is not None:
            try:
                # Share sensor arrays while keeping reference labels out of inference.
                model_input = replace(frame, annotations=None) if frame.annotations is not None else frame
                predictions = self.model.predict(model_input)
                if predictions is not None and predictions.frame_id != frame.frame_id:
                    raise ValueError("Prediction belongs to a different frame")
            except Exception:
                # Keep recording and sensor playback usable after a bad prediction.
                logger.exception("Prediction failed for frame %s", frame.frame_id)
                predictions = None
        return self.builder.build(frame, predictions)
