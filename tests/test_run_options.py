from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from world_model import __main__ as app


class RunOptionsTests(TestCase):
    def test_model_override_applies_once(self):
        with patch.multiple(app, DEFAULT_MODEL="ground_truth", BEVFORMER_BACKEND=lambda frame: []):
            sensors = app.parse_args(["--model", "none"])
            self.assertIsNone(app.select_inference_model(sensors.model))
            self.assertFalse(sensors.annotations)
            model_only = app.parse_args(["--model", "bevformer", "--no-annotations"])
            self.assertIsInstance(app.select_inference_model(model_only.model), app.BEVFormer)
            self.assertFalse(model_only.annotations)
            self.assertTrue(app.parse_args(["--model", "bevformer"]).annotations)
            defaults = app.parse_args([])
            self.assertIsNone(app.select_inference_model(defaults.model))
            self.assertTrue(defaults.annotations)

    def test_mock_is_not_a_capture_mode(self):
        with self.assertRaises(SystemExit) as error:
            app.parse_args(["--capture", "mock"])
        self.assertEqual(error.exception.code, 2)

    def test_default_launch_opens_viewer_after_one_off_capture(self):
        self.assertEqual(app.parse_args(["--capture", "nuscenes"]).mode, "nuscenes")
        self.assertEqual(app.parse_args([]).mode, "viewer")

    def test_replay_defaults_to_recording_root(self):
        with patch.object(app, "DEFAULT_MODE", "replay"):
            self.assertEqual(app.parse_args([]).replay, app.RECORDING_ROOT)

    def test_replay_folder_can_be_pinned_or_overridden(self):
        folder = Path("recorder/2026_12_20_090405")
        with patch.multiple(app, DEFAULT_MODE="replay", DEFAULT_REPLAY_FROM=folder):
            self.assertEqual(app.parse_args([]).replay, folder)
            self.assertEqual(app.parse_args(["--replay"]).replay, app.RECORDING_ROOT)
            self.assertEqual(app.parse_args(["--replay", "other"]).replay, Path("other"))
            self.assertEqual(app.parse_args(["--viewer"]).mode, "viewer")

    def test_capture_uses_configured_defaults_and_accepts_overrides(self):
        output = Path("exports/drive")
        with patch.multiple(app, DEFAULT_MODE="nuscenes", DEFAULT_COUNT=3, DEFAULT_RECORD_TO=output):
            defaults = app.parse_args([])
            override = app.parse_args(["--capture", "nuscenes", "--count", "2", "--record-to", "other"])

        self.assertEqual((defaults.mode, defaults.count, defaults.record_to), ("nuscenes", 3, output))
        self.assertEqual((override.mode, override.count, override.record_to), ("nuscenes", 2, Path("other")))

    def test_viewer_override_ignores_capture_defaults(self):
        with patch.multiple(
            app, DEFAULT_MODE="nuscenes", DEFAULT_COUNT=3, DEFAULT_RECORD_TO=Path("exports/drive"),
            DEFAULT_MODEL="none", DEFAULT_START_FRAME=12,
        ):
            viewer = app.parse_args(["--viewer", "--annotations"])

        self.assertEqual(viewer.mode, "viewer")
        self.assertEqual(viewer.frame, 12)
        self.assertEqual(viewer.model, "none")
        self.assertTrue(viewer.annotations)
        self.assertIsNone(viewer.record_to)
        self.assertIsNone(viewer.count)

    def test_main_chooses_matplotlib_viewer(self):
        with patch.object(app, "load_nuscenes_dataset") as load, \
                patch.object(app, "scene_frame_count", return_value=4), \
                patch.object(app, "MatplotlibViewer") as viewer:
            app.main(["--viewer", "--model", "none"])

        playback, count = viewer.call_args.args
        self.assertIs(playback.dataset, load.return_value)
        self.assertEqual(count, 4)
        self.assertEqual(viewer.call_args.kwargs["start_frame"], app.DEFAULT_START_FRAME)
        viewer.return_value.run.assert_called_once_with()
