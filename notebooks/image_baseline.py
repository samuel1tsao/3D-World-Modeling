"""Pretrained image-only baseline for a SensorFrame."""

from dataclasses import dataclass
from math import ceil, floor

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image

from sensor_frames import SensorFrame


@dataclass
class ImageDetection:
    box_xyxy: tuple[float, float, float, float]
    category: str
    confidence: float
    relative_depth: float


def run_image_baseline(frame: SensorFrame, detector, depth_processor, depth_model):
    # Convert the photo to the format both models expect.
    image = Image.fromarray(frame.image_rgb)
    inputs = depth_processor(images=image, return_tensors="pt").to(depth_model.device)
    with torch.inference_mode():
        outputs = depth_model(**inputs)
    # Resize the distance estimates to match the photo so they line up with the boxes.
    depth_map = depth_processor.post_process_depth_estimation(
        outputs, target_sizes=[(image.height, image.width)],
    )[0]["predicted_depth"].cpu().numpy()

    result = detector.predict(image, verbose=False)[0]
    height, width = depth_map.shape
    detections = []
    for left, top, right, bottom, confidence, category_id in result.boxes.data.cpu().tolist():
        # Use the middle of each box to pick up less of the background.
        x_margin = (right - left) / 4
        y_margin = (bottom - top) / 4
        x_start = max(0, floor(left + x_margin))
        x_end = min(width, ceil(right - x_margin))
        y_start = max(0, floor(top + y_margin))
        y_end = min(height, ceil(bottom - y_margin))
        depth_region = depth_map[y_start:y_end, x_start:x_end]
        # Use the middle estimate so a few unusually near or far pixels have less effect.
        detections.append(ImageDetection(
            box_xyxy=(left, top, right, bottom),
            category=result.names[int(category_id)],
            confidence=confidence,
            relative_depth=float(np.median(depth_region)) if depth_region.size else float("nan"),
        ))
    return detections, depth_map


def display_image_baseline(frame: SensorFrame, detections, depth_map):
    figure, (image_axis, depth_axis) = plt.subplots(2, 1, figsize=(14, 9), layout="constrained")
    image_axis.imshow(frame.image_rgb)
    image_axis.set_title("YOLO11n detections with box depth scores")
    depth_image = depth_axis.imshow(depth_map, cmap="magma")
    depth_axis.set_title("Depth Anything V2 Small")
    figure.colorbar(depth_image, ax=depth_axis, label="Relative inverse depth (higher is closer)")
    for axis in (image_axis, depth_axis):
        axis.set_axis_off()
    for detection in detections:
        left, top, right, bottom = detection.box_xyxy
        image_axis.add_patch(Rectangle((left, top), right - left, bottom - top,
                                       fill=False, edgecolor="cyan", linewidth=1))
        image_axis.text(left, top, f"{detection.category} {detection.confidence:.2f} / {detection.relative_depth:.2f}",
                        color="white", fontsize=8, bbox={"facecolor": "black", "alpha": 0.75, "pad": 1})
    return figure
