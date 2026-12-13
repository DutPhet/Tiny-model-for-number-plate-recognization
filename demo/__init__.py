"""Backend-only demo APIs for VN-EdgeAlpr."""

from demo.engine import (
    DemoEngine,
    DemoFrameOutput,
    DemoVehicleRecord,
)
from demo.registry import (
    ARCHITECTURES,
    PRESETS,
    DemoPreset,
    DemoSelectionConfig,
    WeightCandidate,
    build_runtime_config,
    inspect_weight_file,
    list_candidates_for_module,
    scan_weights_dir,
    selection_from_preset,
    validate_selection,
)

__all__ = [
    "ARCHITECTURES",
    "PRESETS",
    "DemoEngine",
    "DemoFrameOutput",
    "DemoPreset",
    "DemoSelectionConfig",
    "DemoVehicleRecord",
    "WeightCandidate",
    "build_runtime_config",
    "inspect_weight_file",
    "list_candidates_for_module",
    "scan_weights_dir",
    "selection_from_preset",
    "validate_selection",
]
