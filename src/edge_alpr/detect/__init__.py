"""Bộ phát hiện phương tiện (M1) và định vị biển số (M2) (§3.1, §3.3)."""

from edge_alpr.detect.plate import PlateDetector, compute_plate_sharpness
from edge_alpr.detect.vehicle import VehicleDetector

__all__ = ["PlateDetector", "VehicleDetector", "compute_plate_sharpness"]
