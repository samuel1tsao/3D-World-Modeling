"""Run the configured model independently of recording and display."""
import asyncio
import logging
from collections.abc import Callable

from world_model.pipeline.pubsub import Subscription

from .interface import PredictionModel, Predictions


logger = logging.getLogger(__name__)


async def run_model_inference(
    inference_subscription: Subscription,
    model: PredictionModel,
    handle_predictions: Callable[[Predictions], None] | None = None,
) -> None:
    async for frame in inference_subscription:
        try:
            predictions = await asyncio.to_thread(model.predict, frame)
            if predictions.frame_id != frame.frame_id:
                raise ValueError("Prediction belongs to a different frame")
        except Exception:
            logger.exception("Prediction failed for frame %s", frame.frame_id)
            continue

        if handle_predictions is not None:
            handle_predictions(predictions)

    if inference_subscription.dropped:
        logger.info("Skipped %d inference frames", inference_subscription.dropped)
