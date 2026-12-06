"""Tracking components with lazy imports to keep lightweight modules lightweight."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from edge_alpr.tracking.cmc import CameraMotionCompensator
    from edge_alpr.tracking.dispatcher import BatchDispatcher, DispatchDecision
    from edge_alpr.tracking.kalman import KalmanFilter8D
    from edge_alpr.tracking.priority import PrioritySelector
    from edge_alpr.tracking.security_face import SecurityFaceTracker
    from edge_alpr.tracking.stabilizer import ClassStabilizer
    from edge_alpr.tracking.tracker import VehicleTracker

__all__ = [
    "CameraMotionCompensator",
    "BatchDispatcher",
    "ClassStabilizer",
    "DispatchDecision",
    "KalmanFilter8D",
    "PrioritySelector",
    "SecurityFaceTracker",
    "VehicleTracker",
]

_MODULES: dict[str, str] = {
    "CameraMotionCompensator": "cmc",
    "BatchDispatcher": "dispatcher",
    "ClassStabilizer": "stabilizer",
    "DispatchDecision": "dispatcher",
    "KalmanFilter8D": "kalman",
    "PrioritySelector": "priority",
    "SecurityFaceTracker": "security_face",
    "VehicleTracker": "tracker",
}


def __getattr__(name: str) -> Any:
    """Load a tracking component only when its public name is requested."""
    module_name = _MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"edge_alpr.tracking.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
