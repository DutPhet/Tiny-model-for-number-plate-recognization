"""Backend-only demo APIs for Edge ALPR."""

from demo.engine import (
    DemoEngine,
    DemoFaceRecord,
    DemoFrameOutput,
    DemoVehicleRecord,
)
from demo.face_matcher import FaceMatcher, FaceMatchResult, ReferenceFaceRecord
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
from demo.pretrained_adapter import (
    COCO_TO_VN_VEHICLE,
    PRETRAINED_COCO_WARNING,
    PRETRAINED_PERSON_WARNING,
    build_pretrained_pipeline_factory,
)

__all__ = [
    "ARCHITECTURES",
    "COCO_TO_VN_VEHICLE",
    "PRESETS",
    "PRETRAINED_COCO_WARNING",
    "PRETRAINED_PERSON_WARNING",
    "DemoEngine",
    "DemoFaceRecord",
    "DemoFrameOutput",
    "DemoPreset",
    "DemoSelectionConfig",
    "DemoVehicleRecord",
    "FaceMatcher",
    "FaceMatchResult",
    "ReferenceFaceRecord",
    "WeightCandidate",
    "build_runtime_config",
    "build_pretrained_pipeline_factory",
    "inspect_weight_file",
    "list_candidates_for_module",
    "scan_weights_dir",
    "selection_from_preset",
    "validate_selection",
]
