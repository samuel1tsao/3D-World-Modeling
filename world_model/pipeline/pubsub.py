"""Broadcast complete frames on one asyncio loop."""
import asyncio
import math

import numpy as np

from world_model.adapters.sensor_frames import SensorFrame


class SubscriptionClosed(Exception):
    """No queued events remain after unsubscribe or shutdown."""


class Subscription:
    def __init__(self, name, capacity, overflow, unsubscribe, min_interval_s: float):
        self._unsubscribe = unsubscribe
        self.name = name
        self._min_interval_us = math.ceil(min_interval_s * 1_000_000)
        self._next_timestamp_us: int | None = None
        self.capacity = capacity
        self.overflow = overflow
        self.closed = self.failed = False
        self.dropped = self.delivered = self.high_water_mark = 0
        # Reserve one extra slot to wake readers even when the queue is full.
        self._queue = asyncio.Queue(capacity + 1)

    @property
    def depth(self):
        return self._queue.qsize() - int(self.closed)

    def _enqueue(self, event: SensorFrame) -> bool:
        # Sample by capture time before checking queue space. A skipped frame is not an overflow.
        if self._next_timestamp_us is not None and event.reference_timestamp_us < self._next_timestamp_us:
            return True

        if self.depth == self.capacity:
            self.dropped += 1
            if self.overflow == "fail":
                self.failed = True
                self.close()
                return False
            self._queue.get_nowait()
            self._queue.task_done()

        self._queue.put_nowait(event)
        if self._min_interval_us:
            self._next_timestamp_us = event.reference_timestamp_us + self._min_interval_us
        self.high_water_mark = max(self.high_water_mark, self.depth)
        return True

    async def get(self):
        event = await self._queue.get()
        self._queue.task_done()
        if event is None:
            # Leave the end marker for any other waiting or future reader.
            self._queue.put_nowait(None)
            raise SubscriptionClosed(self.name)
        self.delivered += 1
        return event

    async def __aiter__(self):
        while True:
            try:
                yield await self.get()
            except SubscriptionClosed:
                return

    def close(self):
        """Stop accepting events. Readers can still drain the accepted prefix."""
        if not self.closed:
            self.closed = True
            self._unsubscribe(self.name)
            self._queue.put_nowait(None)


class FrameBus:
    """Give each consumer its own ordered queue of shared frame references."""

    def __init__(self):
        self._subscriptions = {}
        self.closed = False

    def subscribe(self, name, *, capacity=100, overflow="fail", min_interval_s: float = 0) -> Subscription:
        if self.closed or not name or name in self._subscriptions:
            raise ValueError("Bus closed or subscriber name unavailable")
        if type(capacity) is not int or capacity < 1 or overflow not in ("fail", "drop_oldest"):
            raise ValueError("Invalid subscription capacity or overflow policy")
        if not math.isfinite(min_interval_s) or min_interval_s < 0:
            raise ValueError("Minimum frame interval must be finite and nonnegative")
        subscription = Subscription(name, capacity, overflow, self._subscriptions.pop, min_interval_s)
        self._subscriptions[name] = subscription
        return subscription

    def publish(self, frame: SensorFrame):
        """Queue the same frame without waiting for any consumer."""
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

    def close(self):
        self.closed = True
        for sub in tuple(self._subscriptions.values()):
            sub.close()
