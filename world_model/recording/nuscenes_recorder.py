"""Copy nuScenes keyframes and publish tables for both recording paths."""
import json
import shutil
from pathlib import Path

from world_model.adapters.sensor_frames import SensorFrame, resolve_scene, sensor_record
from .frame_log import log_sensor_frame
from .recording_library import RECORDING_VERSION, create_recording_directory


CHANNELS = {"CAM_FRONT": "camera", "RADAR_FRONT": "radar", "LIDAR_TOP": "lidar"}


def link_sequence(records: list[dict]) -> None:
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
    """Copy sensor files and publish one scene when the pipeline finishes."""

    def __init__(self, output: Path | None = None, *, source_dataset, source_scene=None,
                 recording_root: Path | None = None):
        if (output is None) == (recording_root is None):
            raise ValueError("Specify either output or recording_root")
        self.dataset = source_dataset
        self.scene = resolve_scene(source_dataset, source_scene)
        self.samples = {}
        self.channels = {name: [] for name in CHANNELS}
        if recording_root is not None:
            self.output = create_recording_directory(recording_root)
        else:
            self.output = Path(output)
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

    def finish(self) -> None:
        """Publish linked tables only after all payload files have been copied."""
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
