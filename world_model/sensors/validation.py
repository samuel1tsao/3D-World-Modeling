"""Reject malformed input before it changes matching or ordering state."""
import numpy as np


def finite_real(array):
    return array.dtype.kind in "iuf" and np.isfinite(array).all()


def rigid_transform(matrix):
    if matrix.shape != (4, 4) or not finite_real(matrix):
        return False
    # Require a proper rotation. Reflections would reverse the rig handedness.
    rotation = matrix[:3, :3].astype(float)
    return (
        np.allclose(matrix[3], [0, 0, 0, 1])
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    )


def camera_valid(image, intrinsics):
    return (
        image.ndim == 3 and image.shape[2] == 3 and image.size > 0
        and image.dtype == np.uint8
        and intrinsics is not None and intrinsics.shape == (3, 3)
        and finite_real(intrinsics)
        and intrinsics[0, 0] > 0 and intrinsics[1, 1] > 0
        and np.allclose(intrinsics[2], [0, 0, 1])
    )


def rejection_reason(reading, last_timestamp):
    if reading.channel not in ("camera", "radar", "lidar"):
        return "unknown_channel"
    timestamp = reading.timestamp_us
    if not isinstance(timestamp, (int, np.integer)) or isinstance(timestamp, bool) or timestamp < 0:
        return "invalid_timestamp"
    if timestamp <= last_timestamp:
        return "out_of_order"

    if not reading.calibration_version:
        return "missing_calibration"
    if not rigid_transform(reading.sensor_to_rig):
        return "invalid_transform"

    data = reading.data
    if reading.channel == "camera":
        if not camera_valid(data, reading.camera_intrinsics):
            return "invalid_camera"
    elif data.ndim != 2 or data.shape[1] != 3 or not finite_real(data):
        return "invalid_points"
    return None
