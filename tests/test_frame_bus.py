import asyncio
import unittest
from dataclasses import replace

from world_model.pipeline.frame_bus import FrameBus, FrameSubscriptionClosed
from world_model.sensors.frame_assembly import assemble_sensor_frames
from tests.sensor_fixtures import mock_sensor_readings


class FrameBusTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_frame_with_independent_overflow_policies(self):
        first = await anext(assemble_sensor_frames(mock_sensor_readings(1)))
        second = replace(first, frame_id="second")
        bus = FrameBus()
        recorder = bus.subscribe("recorder", capacity=1)
        inference = bus.subscribe("inference", capacity=1, overflow="drop_oldest")
        audit = bus.subscribe("audit")
        bus.publish(first)
        with self.assertRaises(ValueError):
            first.camera_intrinsics[0, 0] = 1
        with self.assertRaises(TypeError):
            bus.publish("partial")
        self.assertEqual(bus.publish(second), ("recorder",))
        bus.close()

        self.assertTrue(recorder.failed)
        self.assertIs(await recorder.get(), first)
        self.assertEqual(inference.dropped, 1)
        self.assertIs(await inference.get(), second)
        self.assertIs(await audit.get(), first)
        self.assertIs(await audit.get(), second)
        with self.assertRaises(FrameSubscriptionClosed):
            await recorder.get()

    async def test_sampling_skips_frames_before_overflow_and_leaves_other_subscribers_alone(self):
        first = await anext(assemble_sensor_frames(mock_sensor_readings(1)))
        bus = FrameBus()
        recorder = bus.subscribe("recorder", capacity=1, min_interval_s=0.5)
        inference = bus.subscribe("inference", capacity=1)
        # A 1 kHz source fills the recorder immediately. Only inference drains during the first 500 ms.
        for timestamp in range(0, 500_000, 1000):
            frame = replace(first, reference_timestamp_us=timestamp)
            self.assertEqual(bus.publish(frame), ())
            self.assertIs(await inference.get(), frame)
        self.assertEqual(recorder.dropped, 0)
        self.assertEqual((await recorder.get()).reference_timestamp_us, 0)

        for timestamp in (500_000, 2_000_000, 2_499_999, 2_500_000):
            frame = replace(first, reference_timestamp_us=timestamp)
            self.assertEqual(bus.publish(frame), ())
            self.assertIs(await inference.get(), frame)
            if timestamp == 2_499_999:
                self.assertEqual(recorder.depth, 0)
            else:
                self.assertIs(await recorder.get(), frame)

    def test_invalid_sampling_interval(self):
        for interval in (-1, float("nan"), float("inf")):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                FrameBus().subscribe("recorder", min_interval_s=interval)

    async def test_unsubscribe_and_shutdown_wake_readers(self):
        bus = FrameBus()
        sub = bus.subscribe("one")
        other = bus.subscribe("two")
        tasks = [asyncio.create_task(s.get()) for s in (sub, other)]
        await asyncio.sleep(0)
        sub.close()
        bus.close()
        for task in tasks:
            with self.assertRaises(FrameSubscriptionClosed):
                await asyncio.wait_for(task, 1)
