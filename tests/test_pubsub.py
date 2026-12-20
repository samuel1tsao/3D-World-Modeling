import asyncio
import unittest
from dataclasses import replace

from world_model.pipeline.pubsub import FrameBus, SubscriptionClosed
from world_model.sensors.frame_assembly import assemble_sensor_frames
from world_model.sensors.mock_source import mock_sensor_readings


class BroadcastTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_frame_with_independent_overflow_policies(self):
        first = await anext(assemble_sensor_frames(mock_sensor_readings(1)))
        second = replace(first, frame_id="second")
        bus = FrameBus()
        recorder = bus.subscribe("recorder", capacity=1)
        world = bus.subscribe("world", capacity=1, overflow="drop_oldest")
        audit = bus.subscribe("audit")
        bus.publish(first)
        with self.assertRaises(ValueError):
            first.image_rgb[0, 0, 0] = 1
        with self.assertRaises(TypeError):
            bus.publish("partial")
        self.assertEqual(bus.publish(second), ("recorder",))
        bus.close()

        self.assertTrue(recorder.failed)
        self.assertIs(await recorder.get(), first)
        self.assertEqual(world.dropped, 1)
        self.assertIs(await world.get(), second)
        self.assertIs(await audit.get(), first)
        self.assertIs(await audit.get(), second)
        with self.assertRaises(SubscriptionClosed):
            await recorder.get()

    async def test_unsubscribe_and_shutdown_wake_readers(self):
        bus = FrameBus()
        sub = bus.subscribe("one")
        other = bus.subscribe("two")
        tasks = [asyncio.create_task(s.get()) for s in (sub, other)]
        await asyncio.sleep(0)
        sub.close()
        bus.close()
        for task in tasks:
            with self.assertRaises(SubscriptionClosed):
                await asyncio.wait_for(task, 1)
