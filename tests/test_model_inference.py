"""Exercise the shared model without downloading weights or starting the website."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from world_model import Scene
from world_model.adapters import SensorFrame
from world_model.models import ActiveModel


class ActiveModelTests(unittest.TestCase):
    def test_switch_during_prediction_keeps_each_frame_with_its_model(self):
        started, release = Event(), Event()
        old_frame, new_frame = Mock(spec=SensorFrame), Mock(spec=SensorFrame)
        old_scene, new_scene = Scene(frame_id="first"), Scene(frame_id="second")

        def predict(frame):
            self.assertIs(frame, old_frame)
            started.set()
            self.assertTrue(release.wait(5))
            return old_scene

        replacement = Mock()
        replacement.predict.return_value = new_scene
        with ThreadPoolExecutor(max_workers=2) as workers, ThreadPoolExecutor(max_workers=1) as loader, \
                patch("world_model.models.model_inference.load_model", return_value=replacement) as load:
            active = ActiveModel(loader, Path("weights"), initial=Mock(predict=predict))
            first = workers.submit(active.predict, old_frame)
            try:
                self.assertTrue(started.wait(2))
                active.request_model_change("yolo_lidar")
                # This task runs after activation on the single loader thread.
                status = loader.submit(active.status).result(timeout=2)
                self.assertEqual(status["active"], "yolo_lidar")
                self.assertIs(workers.submit(active.predict, new_frame).result(timeout=2), new_scene)
                replacement.predict.assert_called_once_with(new_frame)
                active.request_model_change("yolo_lidar")
                load.assert_called_once_with("yolo_lidar", Path("weights"))
                active.request_model_change("none")
                self.assertIsNone(active.predict(new_frame))
            finally:
                release.set()
            self.assertIs(first.result(timeout=2), old_scene)

    def test_live_and_recorded_predictions_take_turns_on_one_model(self):
        started, second_ready, release = Event(), Event(), Event()
        first_frame, second_frame = Mock(spec=SensorFrame), Mock(spec=SensorFrame)
        calls = []

        def predict(frame):
            calls.append(frame)
            if frame is first_frame:
                started.set()
                self.assertTrue(release.wait(5))

        def read_second():
            second_ready.set()
            active.predict(second_frame)

        with ThreadPoolExecutor(max_workers=2) as workers:
            active = ActiveModel(workers, Path("weights"), initial=Mock(predict=predict))
            first = workers.submit(active.predict, first_frame)
            try:
                self.assertTrue(started.wait(2))
                second = workers.submit(read_second)
                self.assertTrue(second_ready.wait(2))
                self.assertFalse(second.done())
                self.assertEqual(calls, [first_frame])
            finally:
                release.set()
            first.result(timeout=2)
            second.result(timeout=2)
            self.assertEqual(calls, [first_frame, second_frame])

    def test_missing_weights_keep_current_model_until_disabled(self):
        initial = Mock()
        frame = Mock(spec=SensorFrame)
        with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=1) as loader:
            active = ActiveModel(loader, Path(folder), initial)
            active.request_model_change("yolo_lidar")
            status = loader.submit(active.status).result(timeout=2)
            self.assertEqual(status["active"], "custom")
            self.assertIsNone(status["loading"])
            self.assertIn("yolo11n.pt", status["error"])
            self.assertIs(active.predict(frame), initial.predict.return_value)
            active.request_model_change("none")
            self.assertIsNone(active.status()["error"])
            self.assertIsNone(active.predict(frame))
            initial.predict.assert_called_once_with(frame)
