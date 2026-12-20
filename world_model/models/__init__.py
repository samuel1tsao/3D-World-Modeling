"""Optional prediction models for sensor frames."""
from .interface import ImageDetection, PredictionModel, Predictions
from .bevformer import BEVFormer
from .yolo_depth import YoloDepthAnything
