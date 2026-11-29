"""Phân hệ bám vết đa đối tượng, CMC, Kalman 8D, ổn định lớp và chọn Top-K (§3.1D, §3.2)."""

from edge_alpr.tracking.class_stabilizer import ClassStabilizer
from edge_alpr.tracking.cmc import CameraMotionCompensator
from edge_alpr.tracking.kalman import KalmanFilter8D
from edge_alpr.tracking.priority import PrioritySelector
from edge_alpr.tracking.tracker import VehicleTracker

__all__ = [
    "CameraMotionCompensator",
    "ClassStabilizer",
    "KalmanFilter8D",
    "PrioritySelector",
    "VehicleTracker",
]
