"""Package a completed recording in the layout expected by replay."""
from pathlib import Path
from typing import BinaryIO
from zipfile import ZipFile

from .recording_library import RECORDING_VERSION


def write_recording_zip(dataset, output: BinaryIO) -> None:
    """Include the nuScenes tables, their payload files, and the validation log."""
    root = Path(dataset.dataroot).resolve()
    tables = root / RECORDING_VERSION
    if not (tables / "scene.json").is_file():
        raise FileNotFoundError("The completed recording is unavailable")
    files = {path.relative_to(root) for path in tables.glob("*.json")}
    files.update(Path(row["filename"]) for row in dataset.sample_data + dataset.map)
    if (root / "validation.jsonl").is_file():
        files.add(Path("validation.jsonl"))

    # Store files directly to save CPU. Camera JPEGs are already compressed.
    with ZipFile(output, "w") as archive:
        for relative in sorted(files):
            path = (root / relative).resolve(strict=True)
            if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
                raise ValueError("Recording references a file outside its folder")
            if not path.is_file():
                raise ValueError("Recording references a path that is not a file")
            archive.write(path, arcname=relative.as_posix())
