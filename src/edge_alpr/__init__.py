"""Gói `edge_alpr` — Hệ thống Edge Dashcam ALPR theo Đặc tả Kỹ thuật v3.0.

Lưu ý: Không import `torch`, `paddle` hay `ultralytics` trong gói này (§8.4, §10).
"""

from edge_alpr.config import AlprConfig, ConfigError, load_config
from edge_alpr.contracts import ContractMismatchError, ModelMeta

__version__ = "3.0.0"

__all__ = [
    "AlprConfig",
    "ConfigError",
    "ContractMismatchError",
    "ModelMeta",
    "__version__",
    "load_config",
]
