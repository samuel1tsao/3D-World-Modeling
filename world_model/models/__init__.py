"""Model inference implementations."""
from .interface import ModelInference
from .bevformer import BEVFormer
from .bevfusion import BEVFusion
from .ground_truth import GroundTruth
from .yolo_depth import ImageDetection, YoloLidar

# Keep the original import for callers supplying their own depth detections.
YoloDepthAnything = YoloLidar
