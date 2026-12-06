"""Edge ALPR runtime API for version 5.0."""

from edge_alpr.exceptions import ConfigError, ContractMismatchError
from edge_alpr.config import AlprConfig, load_config
from edge_alpr.pipeline import SecurityFacePipeline, TrafficPipeline, create_pipeline
from edge_alpr.types import (
    Detection,
    FrameResult,
    LetterboxInfo,
    PlateLockEvent,
    PlateObservation,
    ReadResult,
    RoiJob,
    SecurityFaceBox,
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
    "SecurityFacePipeline",
    "Detection",
    "FrameResult",
    "LetterboxInfo",
    "PlateLockEvent",
    "PlateObservation",
    "ReadResult",
    "RoiJob",
    "SecurityFaceBox",
    "TrackResult",
    "__version__",
]
