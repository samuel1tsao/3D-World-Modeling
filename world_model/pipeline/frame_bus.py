"""Broadcast complete frames on one asyncio loop."""
import asyncio
import math
from collections.abc import AsyncIterator, Callable
from typing import Literal

import numpy as np

from world_model.adapters.sensor_frames import SensorFrame


class FrameSubscriptionClosed(Exception):
    """No queued frames remain after unsubscribe or shutdown."""


class FrameSubscription:
    """One consumer's async stream of frames. Closing it lets the consumer drain queued frames."""

    def __init__(self, name: str, capacity: int, overflow: Literal["fail", "drop_oldest"],
                 unsubscribe: Callable[[str], object], min_interval_s: float) -> None:
        self._unsubscribe = unsubscribe
        self.name = name
        self._min_interval_us = math.ceil(min_interval_s * 1_000_000)
        self._next_timestamp_us: int | None = None
        self.capacity = capacity
        self.overflow = overflow
        self.closed = self.failed = False
        self.dropped = self.delivered = self.high_water_mark = 0
        # Reserve one extra slot to wake readers even when the queue is full.
        self._queue: asyncio.Queue[SensorFrame | None] = asyncio.Queue(capacity + 1)

    @property
    def depth(self) -> int:
        return self._queue.qsize() - int(self.closed)

    def _enqueue(self, frame: SensorFrame) -> bool:
        # Sample by capture time before checking queue space. A skipped frame is not an overflow.
        if self._next_timestamp_us is not None and frame.reference_timestamp_us < self._next_timestamp_us:
            return True

        if self.depth == self.capacity:
            self.dropped += 1
            if self.overflow == "fail":
                self.failed = True
                self.close()
                return False
            self._queue.get_nowait()
            self._queue.task_done()

        self._queue.put_nowait(frame)
        if self._min_interval_us:
            self._next_timestamp_us = frame.reference_timestamp_us + self._min_interval_us
        self.high_water_mark = max(self.high_water_mark, self.depth)
        return True

    async def get(self) -> SensorFrame:
        frame = await self._queue.get()
        self._queue.task_done()
        if frame is None:
            # Leave the end marker for any other waiting or future reader.
            self._queue.put_nowait(None)
            raise FrameSubscriptionClosed(self.name)
        self.delivered += 1
        return frame

    async def __aiter__(self) -> AsyncIterator[SensorFrame]:
        while True:
            try:
                yield await self.get()
            except FrameSubscriptionClosed:
                return

    def close(self) -> None:
        """Stop accepting frames and wake waiting readers."""
        if not self.closed:
            self.closed = True
            self._unsubscribe(self.name)
            self._queue.put_nowait(None)


class FrameBus:
    """Give each consumer its own ordered queue of shared frame references."""

    def __init__(self) -> None:
        self._subscriptions: dict[str, FrameSubscription] = {}
        self.closed = False

    def subscribe(self, name: str, *, capacity: int = 100, overflow: Literal["fail", "drop_oldest"] = "fail",
                  min_interval_s: float = 0) -> FrameSubscription:
        """Register a queue with its own sampling interval, capacity and overflow policy."""
        if self.closed or not name or name in self._subscriptions:
            raise ValueError("Bus closed or subscriber name unavailable")
        if type(capacity) is not int or capacity < 1 or overflow not in ("fail", "drop_oldest"):
            raise ValueError("Invalid subscription capacity or overflow policy")
        if not math.isfinite(min_interval_s) or min_interval_s < 0:
            raise ValueError("Minimum frame interval must be finite and nonnegative")
        subscription = FrameSubscription(name, capacity, overflow, self._subscriptions.pop, min_interval_s)
        self._subscriptions[name] = subscription
        return subscription

    def publish(self, frame: SensorFrame) -> tuple[str, ...]:
        """Queue one shared frame without waiting and return the names of failed subscriptions."""
        if self.closed:
            raise RuntimeError("Bus is closed")
        if not isinstance(frame, SensorFrame):
            raise TypeError("Expected a SensorFrame")

        # All consumers see the same image, points and calibration arrays.
        for value in vars(frame).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        for matrix in (frame.sensor_to_rig or {}).values():
            matrix.setflags(write=False)

        if frame.annotations is not None:
            for obj in frame.annotations.objects or ():
                for value in vars(obj).values():
                    if isinstance(value, np.ndarray):
                        value.setflags(write=False)

        failed = []
        # A failed subscription removes itself during delivery.
        for sub in tuple(self._subscriptions.values()):
            if not sub._enqueue(frame):
                failed.append(sub.name)
        return tuple(failed)

    def close(self) -> None:
        self.closed = True
        for sub in tuple(self._subscriptions.values()):
            sub.close()
