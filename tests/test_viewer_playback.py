"""Check stored frame requests without an installed dataset."""
import asyncio
import unittest
from unittest.mock import Mock, patch

from world_model.adapters import SensorFrame
from world_model.viewer import ViewerPlayback


class ViewerPlaybackTests(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_seek_matches_only_the_latest_loaded_frame(self):
        playback = ViewerPlayback(None, "test", 3)
        frames = playback.sensor_frames()
        self.addAsyncCleanup(frames.aclose)
        first, second = Mock(spec=SensorFrame), Mock(spec=SensorFrame)
        first.frame_id = second.frame_id = "sample-1"
        with patch("world_model.viewer.playback.read_sensor_frame", side_effect=[first, second]):
            first_id = playback.request_frame(1)
            self.assertIs(await asyncio.wait_for(anext(frames), 2), first)
            self.assertEqual(playback.request_id_for(first), first_id)
            second_id = playback.request_frame(1)
            self.assertIs(await asyncio.wait_for(anext(frames), 2), second)
            self.assertNotEqual(first_id, second_id)
            self.assertIsNone(playback.request_id_for(first))
            self.assertEqual(playback.request_id_for(second), second_id)

    async def test_closing_playback_discards_pending_read(self):
        playback = ViewerPlayback(None, "test", 3)
        playback.request_frame(1)
        playback.close()
        with patch("world_model.viewer.playback.read_sensor_frame") as read:
            self.assertIsNone(await asyncio.wait_for(anext(playback.sensor_frames(), None), 2))
            read.assert_not_called()
