"""VN-EdgeAlpr runtime API for version 5.0."""

from edge_alpr.exceptions import ConfigError, ContractMismatchError
from edge_alpr.config import AlprConfig, load_config
from edge_alpr.pipeline import TrafficPipeline, create_pipeline
from edge_alpr.types import (
    Detection,
    FrameResult,
    LetterboxInfo,
    PlateLockEvent,
    PlateObservation,
    ReadResult,
    RoiJob,
    TrackResult,
)

__version__ = "5.0.0"

__all__ = [
    "ConfigError",
    "ContractMismatchError",
    "AlprConfig",
    "load_config",
    "create_pipeline",
    "TrafficPipeline",
    "Detection",
    "FrameResult",
    "LetterboxInfo",
    "PlateLockEvent",
    "PlateObservation",
    "ReadResult",
    "RoiJob",
    "TrackResult",
    "__version__",
]
