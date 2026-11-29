"""Gói ``edge_alpr`` — Hệ thống Edge Dashcam ALPR theo Đặc tả Kỹ thuật v3.0.

Lưu ý: Không import ``torch``, ``paddle`` hay ``ultralytics`` trong gói này (§8.4, §10).
"""

from edge_alpr.config import AlprConfig, ConfigError, load_config
from edge_alpr.contracts import ContractMismatchError, ModelMeta
from edge_alpr.types import (
    Detection,
    FrameAlprResult,
    LetterboxInfo,
    PlateLockEvent,
    PlateObservation,
    RoiJob,
    TrackedPlateResult,
)

__version__ = "3.0.0"

__all__ = [
    # Config
    "AlprConfig",
    "ConfigError",
    "load_config",
    # Contracts
    "ContractMismatchError",
    "ModelMeta",
    # Types
    "Detection",
    "FrameAlprResult",
    "LetterboxInfo",
    "PlateLockEvent",
    "PlateObservation",
    "RoiJob",
    "TrackedPlateResult",
    # Version
    "__version__",
]
