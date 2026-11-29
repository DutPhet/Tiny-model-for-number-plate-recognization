"""Phân hệ điều phối luồng thu khung, plate worker bất đồng bộ và pipeline chính (§1.5, §4.3, §5.1)."""

from edge_alpr.runtime.capture import CapturedFrame, FrameCapture, SourceError
from edge_alpr.runtime.pipeline import AlprPipeline, run_cli_pipeline
from edge_alpr.runtime.plate_worker import PlateWorker

__all__ = [
    "AlprPipeline",
    "CapturedFrame",
    "FrameCapture",
    "PlateWorker",
    "SourceError",
    "run_cli_pipeline",
]
