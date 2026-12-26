"""Log sensor frames and optionally save them in nuScenes format."""
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from world_model.adapters.sensor_frames import SensorFrame, resolve_scene, sensor_record
from .frame_log import log_sensor_frame


CHANNELS = {"CAM_FRONT": "camera", "RADAR_FRONT": "radar", "LIDAR_TOP": "lidar"}
RECORDING_VERSION = "v1.0-test"


def create_recording_directory(root: Path) -> Path:
    """Reserve a local-time folder, including simultaneous capture starts."""
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    index = 0
    while True:
        folder = root / (stamp if index == 0 else f"{stamp}_{index}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            index += 1


def completed_recordings(root: Path) -> list[Path]:
    """Only finish() publishes the version directory, so skip interrupted runs."""
    candidates = {}
    if root.is_dir():
        for folder in root.iterdir():
            match = re.fullmatch(r"(\d{4}_\d{2}_\d{2}_\d{6})(?:_(\d+))?", folder.name)
            if (match and folder.resolve().parent == root.resolve()
                    and (folder / RECORDING_VERSION / "scene.json").is_file()):
                candidates[match[1], int(match[2] or 0)] = folder
    return [candidates[key] for key in sorted(candidates, reverse=True)]


def latest_recording(root: Path) -> Path:
    recordings = completed_recordings(root)
    if not recordings:
        raise FileNotFoundError(f"No completed recordings in {root}. Run --capture nuscenes first.")
    return recordings[0]


def delete_completed_recording(root: Path, name: str) -> None:
    """Remove one completed capture from the library before removing its files."""
    root = root.resolve()
    folder = next((item for item in completed_recordings(root) if item.name == name), None)
    if folder is None or folder.resolve() != folder:
        raise FileNotFoundError("Saved recording is unavailable")
    manifest = folder / RECORDING_VERSION / "scene.json"
    if manifest.resolve() != manifest:
        raise FileNotFoundError("Saved recording is unavailable")
    # Unpublish the run first so an interrupted cleanup cannot offer it for replay.
    manifest.unlink()
    shutil.rmtree(folder)


def link_sequence(records):
    """Rebuild links so a shorter recording never points outside itself."""
    for index, record in enumerate(records):
        record["prev"] = records[index - 1]["token"] if index else ""
        record["next"] = records[index + 1]["token"] if index + 1 < len(records) else ""


def publish_recording_tables(output: Path, tables: dict[str, list[dict]]) -> None:
    """Expose the version directory to replay only after every table is written."""
    staging = output / ".incomplete"
    staging.mkdir()
    for name, rows in tables.items():
        (staging / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    staging.rename(output / RECORDING_VERSION)


class NuScenesRecorder:
    """Log every frame and write a nuScenes dataset when an output is configured."""

    def __init__(self, output=None, *, source_dataset=None, source_scene=None,
                 recording_root: Path | None = None):
        self.output = Path(output) if output is not None else None
        self.dataset = source_dataset
        self.scene = None
        self.samples = {}
        self.channels = {name: [] for name in CHANNELS}
        if self.output is None and recording_root is None:
            return
        if source_dataset is None:
            raise NotImplementedError(
                "Writing live frames to nuScenes requires a sensor file and pose encoder."
            )
        self.scene = resolve_scene(source_dataset, source_scene)
        if self.output is None:
            self.output = create_recording_directory(recording_root)
        else:
            self.output.mkdir(parents=True, exist_ok=False)

    def _copy_file(self, filename):
        root = Path(self.dataset.dataroot).resolve()
        relative = Path(filename)
        if relative.anchor or ".." in relative.parts:
            raise ValueError(f"Expected a relative sensor path: {filename}")
        source = root / relative
        target = self.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def write_sensor_frame(self, frame: SensorFrame) -> None:
        """Log each frame and write it to the configured nuScenes output."""
        log_sensor_frame(frame)
        if self.output is None:
            return

        self._write_nuscenes_frame(frame)

    def _write_nuscenes_frame(self, frame: SensorFrame) -> None:
        # The current encoder copies original nuScenes files and records.
        result = {"sample_token": frame.frame_id, "timestamp_us": frame.reference_timestamp_us}
        try:
            self._copy_sample(frame)
            result["status"] = "accepted"
        except Exception as exc:
            result.update(status="failed", error=str(exc))
            raise
        finally:
            with (self.output / "validation.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(result) + "\n")

    def _copy_sample(self, frame):
        # Rig-space XYZ omits fields from the source radar and LiDAR files.
        # Use the sample token to retain the original sensor-space measurements.
        sample = self.dataset.get("sample", frame.frame_id)
        if sample["scene_token"] != self.scene["token"] or frame.frame_id in self.samples:
            raise ValueError(f"Unexpected or duplicate sample {frame.frame_id}")
        if sample["timestamp"] != frame.reference_timestamp_us:
            raise ValueError(f"Sample timestamp mismatch for {frame.frame_id}")

        for name, records in self.channels.items():
            data = sensor_record(self.dataset, sample, name)
            if data["timestamp"] != frame.capture_timestamps_us[CHANNELS[name]]:
                raise ValueError(f"{name} timestamp mismatch for {frame.frame_id}")
            self._copy_file(data["filename"])
            # The devkit adds these two lookup fields in memory.
            records.append({k: v for k, v in data.items() if k not in ("channel", "sensor_modality")})
        self.samples[frame.frame_id] = {k: v for k, v in sample.items() if k not in ("data", "anns")}

    def _related_records(self, table, rows, key):
        tokens = dict.fromkeys(row[key] for row in rows)
        return [self.dataset.get(table, token) for token in tokens]

    def finish(self):
        """Publish linked tables only after all payload files have been copied."""
        if self.output is None:
            return
        samples = list(self.samples.values())
        if not samples:
            raise ValueError("No samples recorded")
        link_sequence(samples)
        for records in self.channels.values():
            link_sequence(records)
        captures = [row for records in self.channels.values() for row in records]
        mounts = self._related_records("calibrated_sensor", captures, "calibrated_sensor_token")

        scene = dict(self.scene, nbr_samples=len(samples), first_sample_token=samples[0]["token"],
                     last_sample_token=samples[-1]["token"])
        log = self.dataset.get("log", scene["log_token"]).copy()
        map_record = self.dataset.get("map", log.pop("map_token")).copy()
        map_record.pop("mask")
        map_record["log_tokens"] = [log["token"]]
        self._copy_file(map_record["filename"])

        tables = {
            "scene": [scene], "log": [log], "map": [map_record],
            "sample": samples, "sample_data": captures,
            "ego_pose": self._related_records("ego_pose", captures, "ego_pose_token"),
            "calibrated_sensor": mounts,
            "sensor": self._related_records("sensor", mounts, "sensor_token"),
            "category": [], "attribute": [], "visibility": [], "instance": [], "sample_annotation": [],
        }
        publish_recording_tables(self.output, tables)
