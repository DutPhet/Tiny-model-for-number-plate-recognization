"""Phân hệ đọc ký tự (M3), tiền xử lý unwrap, luật biển số VN, gom phiếu và màu biển (§3.3, §3.4)."""

from edge_alpr.plate.color import PlateColorEstimator
from edge_alpr.plate.ocr import PlateOcrRecognizer
from edge_alpr.plate.ocr_preprocess import ocr_preprocess
from edge_alpr.plate.rules import (
    clean_plate_text,
    format_plate_display,
    is_unsupported_foreign_plate,
    is_valid_vn_plate,
)
from edge_alpr.plate.voting import PlateVoteAggregator

__all__ = [
    "PlateColorEstimator",
    "PlateOcrRecognizer",
    "PlateVoteAggregator",
    "clean_plate_text",
    "format_plate_display",
    "is_unsupported_foreign_plate",
    "is_valid_vn_plate",
    "ocr_preprocess",
]
