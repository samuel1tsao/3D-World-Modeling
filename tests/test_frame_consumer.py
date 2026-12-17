import unittest
from types import SimpleNamespace

from world_model.sensor_stream import FrameConsumer, FrameQueue, FrameWorker


class FrameConsumerTests(unittest.IsolatedAsyncioTestCase):
    async def test_consumer_processes_submitted_frames_in_order(self):
        queue = FrameQueue()
        worker = FrameWorker(queue, interval_s=0)
        consumer = FrameConsumer(queue, lambda frame: frame.value * 2)
        worker.submit_frame(SimpleNamespace(value=2))
        worker.submit_frame(SimpleNamespace(value=3))
        self.assertEqual(await consumer.consume_one(), 4)
        self.assertEqual(await consumer.consume_one(), 6)

    async def test_explicit_selection_bypasses_rate_limit(self):
        now = [0.0]
        queue = FrameQueue()
        worker = FrameWorker(queue, clock=lambda: now[0])
        self.assertTrue(worker.submit_frame(SimpleNamespace(value=1)))
        self.assertFalse(worker.submit_frame(SimpleNamespace(value=2)))
        self.assertTrue(worker.submit_frame(SimpleNamespace(value=3), force=True))
        self.assertEqual((await queue.get()).value, 1)
        self.assertEqual((await queue.get()).value, 3)
