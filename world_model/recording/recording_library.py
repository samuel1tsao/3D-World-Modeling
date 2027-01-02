"""Reserve recording folders and manage completed runs for the website."""
import re
import shutil
from datetime import datetime
from pathlib import Path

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
        raise FileNotFoundError(
            f"No completed recordings in {root}. Use Record and Stop under Live sensors on the website."
        )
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
