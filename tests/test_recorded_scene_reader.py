"""Exercise scene selection and reads without a website or installed nuScenes data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from world_model.recording.recording_library import RECORDING_VERSION
from world_model.sensors.recorded_scene_reader import RecordedSceneReader


class RecordedSceneReaderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.reader = RecordedSceneReader(self.root, self.root / "dataset", "v1.0-mini")

    async def test_scene_switch_keeps_each_read_bound_to_its_scene(self):
        dataset = Mock(scene=[{"name": name, "token": name, "nbr_samples": 2} for name in ("a", "b")])
        with patch("world_model.sensors.recorded_scene_reader.load_nuscenes_dataset", return_value=dataset) as load:
            first = self.reader.open_nuscenes_scene("a")
            second = self.reader.open_nuscenes_scene("b")
            load.assert_called_once_with(self.root / "dataset", "v1.0-mini")
        with patch("world_model.sensors.recorded_scene_reader.read_sensor_frame") as read:
            await second.read_frame(1)
            frames = [frame async for frame in first.read_frames(count=3)]
            self.assertEqual(len(frames), 2)
            self.assertEqual(read.call_args_list, [call(dataset, "b", 1), call(dataset, "a", 0), call(dataset, "a", 1)])

    def test_cached_recording_must_still_be_published(self):
        self.assertIsNone(self.reader.open_recording())
        folder = self.root / "2026_12_20_090405"
        manifest = folder / RECORDING_VERSION / "scene.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("[]")
        dataset = Mock(scene=[{"name": "webcam", "token": "camera-scene", "nbr_samples": 1}])
        with patch("world_model.sensors.recorded_scene_reader.load_nuscenes_dataset", return_value=dataset) as load:
            newest = self.reader.open_recording()
            self.assertIs(self.reader.open_recording(folder.name), newest)
            load.assert_called_once_with(folder, RECORDING_VERSION)
            manifest.unlink()
            with self.assertRaises(FileNotFoundError):
                self.reader.open_recording(folder.name)
            self.assertIsNone(self.reader.open_recording())
