"""Check website frame requests independently of sensor files."""
import asyncio
import unittest
from unittest.mock import Mock

from world_model.adapters import SensorFrame
from world_model.sensors.recorded_scene_reader import RecordedScene
from world_model.user_interface.frame_requests import FrameRequests


class FrameRequestTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = FrameRequests()
        self.frames = self.requests.sensor_frames()
        self.addAsyncCleanup(self.frames.aclose)
        self.scene = Mock(spec=RecordedScene)

    async def test_repeated_seek_matches_only_the_latest_loaded_frame(self):
        first, second = Mock(spec=SensorFrame), Mock(spec=SensorFrame)
        first.frame_id = second.frame_id = "sample-1"
        self.scene.read_frame.side_effect = [first, second]
        first_id = self.requests.request_frame(self.scene, 1)
        self.assertIs(await asyncio.wait_for(anext(self.frames), 2), first)
        self.assertEqual(self.requests.request_id_for(first), first_id)
        second_id = self.requests.request_frame(self.scene, 1)
        self.assertIs(await asyncio.wait_for(anext(self.frames), 2), second)
        self.assertNotEqual(first_id, second_id)
        self.assertIsNone(self.requests.request_id_for(first))
        self.assertEqual(self.requests.request_id_for(second), second_id)

    async def test_new_scene_replaces_pending_read(self):
        other = Mock(spec=RecordedScene)
        self.requests.request_frame(self.scene, 1)
        self.requests.request_frame(other, 2)
        await asyncio.wait_for(anext(self.frames), 2)
        self.scene.read_frame.assert_not_awaited()
        other.read_frame.assert_awaited_once_with(2)

    async def test_failed_read_reports_its_request_and_allows_retry(self):
        error = OSError("missing camera file")
        frame = Mock(spec=SensorFrame)
        self.scene.read_frame.side_effect = [error, frame]
        errors = []

        def retry(request_id, exception):
            errors.append((request_id, exception))
            self.requests.request_frame(self.scene, 1)

        failed_id = self.requests.request_frame(self.scene, 0, report_error=retry)
        self.assertIs(await asyncio.wait_for(anext(self.frames), 2), frame)
        self.assertEqual(errors, [(failed_id, error)])

    async def test_close_discards_pending_read(self):
        self.requests.request_frame(self.scene, 1)
        self.requests.close()
        self.assertIsNone(await asyncio.wait_for(anext(self.frames, None), 2))
        self.scene.read_frame.assert_not_awaited()
