"""Compressed camera data shared by capture, recording and inference."""
from dataclasses import dataclass, field
from io import BytesIO

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CameraImage:
    """Read dimensions from the header and keep only the original encoded bytes."""

    data: bytes = field(repr=False)
    encoding: str = field(init=False)
    width: int = field(init=False)
    height: int = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("Camera data must be immutable bytes")
        with Image.open(BytesIO(self.data), formats=("JPEG", "PNG")) as image:
            # V4L2 packets can contain padding after the JPEG end marker.
            if image.format == "JPEG" and b"\xff\xd9" not in self.data:
                raise OSError("Incomplete JPEG camera frame")
            object.__setattr__(self, "encoding", image.format.lower())
            object.__setattr__(self, "width", image.width)
            object.__setattr__(self, "height", image.height)

    def decode_rgb(self) -> np.ndarray:
        """Return read-only RGB pixels without retaining them in the recording queue."""
        with Image.open(BytesIO(self.data)) as image:
            return np.asarray(image.convert("RGB"))
